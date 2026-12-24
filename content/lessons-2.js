// Level 2: the link with CFD, FEM and machine learning.
const t = String.raw;

export default [
{
  id: 'methods', level: 2, title: 'Same equation, four machines', minutes: 8,
  body: t`
<p class="lead">Finite differences, finite volumes, finite elements and PINNs all replace an unknown function by a finite set of numbers and ask the residual to vanish in some sense. Seen this way the PINN is a relative, not an alien.</p>
<p>Every one of them writes the unknown as \(\hat u(x;\theta)\) and demands</p>
$$\int_\Omega w_k(x)\; r\big(\hat u(x;\theta)\big)\, dx = 0$$
<p>for a set of test functions \(w_k\), or, in the case of a PINN, minimises \(\int r^2\,dx\). The choices differ:</p>
<div class="scroll"><table class="stack"><thead><tr><th>Method</th><th>Unknown written as</th><th>Residual is</th><th>Numbers found by</th></tr></thead><tbody>
<tr><td>Finite differences</td><td>Values at grid points</td><td>zero at each grid point</td><td>Sparse linear systems</td></tr>
<tr><td>Finite volumes (OpenFOAM)</td><td>Cell averages</td><td>zero on average in each cell, so fluxes balance</td><td>Sparse linear systems, repeated for nonlinear flow</td></tr>
<tr><td>Finite elements (FEniCS)</td><td>Piecewise polynomials on a mesh</td><td>orthogonal to every test polynomial</td><td>Sparse linear systems</td></tr>
<tr><td>PINN</td><td>One smooth network on the whole domain</td><td>small in the mean square at sample points</td><td>Nonlinear optimisation</td></tr>
</tbody></table></div>
<figure data-figure="mesh"></figure>
<h2>What follows from the last column</h2>
<ul>
<li><b>Cost.</b> A sparse linear system for a million cells is routine. A nonlinear optimisation over a few thousand coupled parameters is slow. This is the main reason why PINNs lose on plain forward problems.</li>
<li><b>Conservation.</b> Finite volumes conserve mass and momentum cell by cell, however coarse the mesh. A PINN conserves only as well as its loss is small. Check global balances.</li>
<li><b>Convergence.</b> Halving the cell size of a second-order scheme divides the error by four, predictably. Doubling the size of a network gives no such guarantee, because the optimiser may stop first.</li>
<li><b>Freedom.</b> A network accepts scattered data, unknown coefficients and extra input parameters without changing its structure. A mesh-based code needs an adjoint, an outer loop or a new run for each.</li>
</ul>
<div class="key"><b>Remember</b><p>A PINN is a least-squares collocation method whose trial function is a neural network.</p></div>`,
  quiz: [{ q: 'Which method guarantees that mass is conserved in every cell, even on a coarse mesh?', a: ['PINN', 'Finite volume method', 'Neither'], right: 1, why: 'The finite volume method balances fluxes over each cell by construction. A PINN only makes the divergence small.' }],
},
{
  id: 'equations', level: 2, title: 'Do the Navier-Stokes equations change?', minutes: 10,
  body: t`
<p class="lead">No. A PINN for incompressible flow solves the same equations as OpenFOAM. What changes is what you do with them.</p>
$$\begin{aligned} \nabla\cdot\mathbf u &= 0\\ \frac{\partial \mathbf u}{\partial t} + (\mathbf u\cdot\nabla)\mathbf u &= -\nabla p + \frac1{Re}\nabla^2\mathbf u \end{aligned}$$
<p>OpenFOAM integrates them over cells, linearises, and couples pressure and velocity with SIMPLE or PISO. A PINN moves everything to one side and squares it:</p>
$$\begin{aligned} r_c &= u_x + v_y\\ r_u &= u_t + u u_x + v u_y + p_x - \tfrac1{Re}(u_{xx}+u_{yy})\\ r_v &= v_t + u v_x + v v_y + p_y - \tfrac1{Re}(v_{xx}+v_{yy})\\[4pt] L &= \langle r_c^2\rangle + \langle r_u^2\rangle + \langle r_v^2\rangle + \text{boundary terms} \end{aligned}$$
<p>There is no pressure-correction equation, no upwinding and no time step. Pressure is just another output of the network, and continuity is one more term in the loss.</p>
<h2>Forms you may choose</h2>
<p>These rewrite the equations without changing their solution. Each has its reason.</p>
<div class="scroll"><table class="stack"><thead><tr><th>Form</th><th>Network output</th><th>Why use it</th></tr></thead><tbody>
<tr><td>Velocity and pressure</td><td>u, v, p</td><td>Direct, works in 3D. Used in cases 2, 3 and 4.</td></tr>
<tr><td>Stream function</td><td>ψ, p with u = ψ<sub>y</sub>, v = −ψ<sub>x</sub></td><td>Continuity holds exactly. Needs third derivatives, 2D only.</td></tr>
<tr><td>Stream function and stresses</td><td>ψ, p, σ</td><td>Lower derivatives and easier training [[rao]].</td></tr>
<tr><td>Velocity and vorticity</td><td>u, v, ω</td><td>No pressure. Wall vorticity is not given directly.</td></tr>
</tbody></table></div>
<h2>Changes that are good practice, not new physics</h2>
<ul>
<li><b>Non-dimensional variables.</b> Networks train best when inputs, outputs and residuals are of order one. Divide lengths by \(D\), velocities by \(U\), pressure by \(\rho U^2\). In SI units a pressure of 10⁵ Pa beside a velocity of 0.01 m/s would ruin the training.</li>
<li><b>Weights on the residuals.</b> They change which errors matter first, not the solution at zero loss.</li>
</ul>
<h2>Where the model itself does change</h2>
<p>As in CFD, only if you choose another physical model. For RANS you add the Reynolds stresses, and then either a turbulence model or measured data must close the system, because the closure problem does not go away. Eivazi and co-authors used no turbulence model but supplied data, Reynolds stresses included, on the domain boundary [[eivazi]]. Adding artificial viscosity to help a PINN through shocks also changes the equation, just as it does in a finite volume scheme, and should be reported.</p>
<div class="key"><b>Answer</b><p>You do not modify the Navier-Stokes equations. You turn their residual into a loss, usually in non-dimensional form.</p></div>`,
  quiz: [{ q: 'What replaces the SIMPLE pressure-correction loop in a PINN?', a: ['A Poisson solver inside the network', 'Nothing: pressure is a network output and continuity is a loss term', 'A turbulence model'], right: 1, why: 'All equations are satisfied together by the optimiser, so no segregated coupling is needed.' }, { q: 'Which of these changes the physics that is solved?', a: ['Dividing lengths by the diameter', 'Using a stream function in 2D', 'Adding artificial viscosity'], right: 2, why: 'The first two are equivalent rewrites. Extra viscosity solves a different equation.' }],
},
{
  id: 'solids', level: 2, title: 'Solids and heat: strong, weak and energy form', minutes: 10,
  body: t`
<p class="lead">FEM users work with the weak form. A PINN can use the strong form, the weak form or the energy. The physics, equilibrium, compatibility and Hooke’s law, is the same in all three.</p>
<h3>Strong form</h3>
$$\begin{aligned} \nabla\cdot\boldsymbol\sigma + \mathbf b &= 0\\ \boldsymbol\sigma &= \mathbf C:\boldsymbol\varepsilon\\ \boldsymbol\varepsilon &= \tfrac12(\nabla\mathbf u+\nabla\mathbf u^T) \end{aligned}$$
<p>The loss is the mean square of the residual at points. With displacements as output it needs second derivatives. If the stresses are outputs too, first derivatives are enough and Hooke’s law becomes one more residual. Separate networks for displacements and stresses are reported to work better than one [[haghighat]].</p>
<h3>Weak form</h3>
$$\int_\Omega \boldsymbol\sigma(\mathbf u):\boldsymbol\varepsilon(\mathbf w)\,d\Omega = \int_\Omega \mathbf b\cdot\mathbf w\,d\Omega + \int_{\Gamma_t}\bar{\mathbf t}\cdot\mathbf w\,d\Gamma$$
<p>FEM takes \(\mathbf u\) and \(\mathbf w\) from the same piecewise polynomials. A <b>variational PINN</b> takes \(\mathbf u\) from the network and \(\mathbf w\) from polynomials, and squares what is left over for each \(\mathbf w\) [[hpvpinn]].</p>
<h3>Energy form</h3>
$$\Pi(\mathbf u) = \int_\Omega \tfrac12\,\boldsymbol\sigma:\boldsymbol\varepsilon\,d\Omega - \int_\Omega \mathbf b\cdot\mathbf u\,d\Omega - \int_{\Gamma_t}\bar{\mathbf t}\cdot\mathbf u\,d\Gamma$$
<p>The solution minimises the potential energy. So the energy itself can be the loss, which is the <b>deep energy method</b> [[energy]]. This is the closest relative of FEM: the same functional and the same natural boundary conditions, with a network in place of shape functions.</p>
<p>Because the network is one more admissible displacement field, its energy can never fall below the exact minimum, as long as the integrals are accurate. At the minimum the strain energy therefore approaches the exact value from below, as in FEM.</p>
<h2>All forms on one plate</h2>
<p>Peak stress at a hole, d/W = 0.5, in multiples of the applied tension:</p>
<div class="scroll"><table class="stack"><thead><tr><th>Solution</th><th class="n">Peak stress</th><th class="n">Run time</th></tr></thead><tbody>
<tr><td>Series solution (reference)</td><td class="n">{{plate.series|4}}</td><td class="n">–</td></tr>
<tr><td>FEniCS, weak form</td><td class="n">{{plate.fem.peak|4}}</td><td class="n">{{plate.fem.seconds|s}}</td></tr>
<tr><td>PINN, energy form</td><td class="n">{{plate.energy.peak|4}}</td><td class="n">{{plate.energy.seconds|s}}</td></tr>
<tr><td>PINN, strong form</td><td class="n">{{plate.strong.peak|4}}</td><td class="n">{{plate.strong.seconds|s}}</td></tr>
</tbody></table></div>
<h2>Heat conduction</h2>
<p>The same three forms exist for \(-\nabla\cdot(k\nabla T)=q\). Where \(k\) jumps, between steel and water for example, the strong form does not hold across the interface. The conditions there, equal temperature and equal flux \(k\,\partial T/\partial n\), have to be added, which <a href="#case-exchanger">case 5</a> does with one network per material. FEM gets the flux condition for free from the weak form.</p>
<div class="key"><b>Rule of thumb</b><p>Linear elasticity with smooth loads: try the energy form first. Inverse problems and flow: strong form. Discontinuous data or rough solutions: weak form or domain decomposition.</p></div>`,
  quiz: [{ q: 'Why does the free edge of the hole not appear in the energy-form PINN?', a: ['It was forgotten', 'Zero traction is a natural condition of the energy minimum', 'The hole is too small'], right: 1, why: 'The term for the applied traction is zero there, and minimising the energy then enforces σ·n = 0, as in FEM.' }],
},
{
  id: 'surrogates', level: 2, title: 'PINN, surrogate or operator?', minutes: 10,
  body: t`
<p class="lead">“Machine learning for simulation” covers several very different things. Ask two questions: what goes into the loss, and what goes into the network?</p>
<div class="scroll"><table class="stack"><thead><tr><th>Approach</th><th>Input to the network</th><th>Loss</th><th>Solved cases needed</th></tr></thead><tbody>
<tr><td>Data-driven surrogate</td><td>Design parameters, perhaps x</td><td>Mismatch with solved cases</td><td>Many</td></tr>
<tr><td>Plain PINN</td><td>x, t</td><td>Residual, boundary conditions</td><td>None, but one training per problem</td></tr>
<tr><td>Parametric PINN</td><td>x, t and parameters</td><td>Residual over a range of parameters</td><td>None, one training for the range</td></tr>
<tr><td>Neural operator (DeepONet, FNO)</td><td>A whole input function: load, inlet profile, conductivity map</td><td>Mismatch with solved cases</td><td>Many</td></tr>
<tr><td>Physics-informed operator</td><td>A whole input function</td><td>Residual, with or without data</td><td>Few or none</td></tr>
</tbody></table></div>
<p>A data-driven surrogate can be excellent when hundreds of runs exist and new designs stay within their range. It knows nothing about conservation of mass, and nothing warns you when it leaves its range.</p>
<h2>An experiment you can repeat</h2>
<p>The same network, 20 × 3 neurons, learns the fin temperature for all \(m\) between 1 and 4. One version sees only solved cases. One sees only the equation. One sees both.</p>
<figure data-chart="surrogate"></figure>
<ul>
<li><b>Few cases:</b> with {{surrogate.k0}} solved cases the data-only network has an error of {{surrogate.data0|e}}. The PINN without any case reaches {{surrogate.pinn|e}}.</li>
<li><b>Many cases:</b> with {{surrogate.k1}} cases the data-only network comes to {{surrogate.data1|e}}. With enough data for a smooth one-parameter problem, the equation is not needed.</li>
<li><b>Outside the range</b> (\(m\) from 4 to 8): the PINN’s error grows to {{surrogate.pinnBeyond|e}}, and the data-only network with {{surrogate.k1}} cases gives {{surrogate.data1Beyond|e}}. Neither is safe there. A PINN knows the physics only where the residual was sampled.</li>
</ul>
<h2>Where the cost sits</h2>
<p>A surrogate pays for the solved cases first and is cheap afterwards. A parametric PINN pays in training. A plain PINN pays again for each case, as a solver does. For a fair comparison count all of it.</p>
<div class="key"><b>Remember</b><p>“Physics-informed” describes the loss. “Surrogate” describes the use. A parametric PINN is both.</p></div>`,
  quiz: [{ q: 'A plain PINN was trained for Re = 20. You now need Re = 40. What do you do?', a: ['Evaluate the same network at Re = 40', 'Train again, perhaps starting from the old weights', 'Rescale the output by two'], right: 1, why: 'Re was a constant in the loss, not an input. Starting from the trained weights often saves time.' }, { q: 'What does a neural operator take as input that a parametric PINN usually does not?', a: ['A whole function, such as an inlet profile', 'The coordinate x', 'The Reynolds number'], right: 0, why: 'Operators map functions to functions. A parametric PINN handles a few numbers.' }],
},
{
  id: 'inverse', level: 2, title: 'Inverse problems: where PINNs earn their keep', minutes: 9,
  body: t`
<p class="lead">You have measurements and want what caused them: a viscosity, a heat transfer coefficient, a pressure field nobody measured. This is where a PINN needs least extra work.</p>
<p>Make the unknown coefficient \(\nu\) one more trainable number and add the measurements to the loss:</p>
$$L(\theta,\nu) = \underbrace{\langle r(\hat u;\nu)^2\rangle}_{\text{equation}} + \lambda\,\underbrace{\frac1M\sum_{j=1}^{M}\big|\hat u(x_j)-u_j\big|^2}_{\text{measurements}}$$
<p>Nothing else changes. The review by Cai and co-authors makes the same point: the forward and inverse formulations are identical [[cai]].</p>
<h2>Try it on the fin</h2>
<div class="panel" data-lab="inverse"></div>
<h2>A harder one: viscosity and pressure from a wake</h2>
<p>In <a href="#case-wake">case 4</a> the PINN receives {{wake.samples|0}} scattered velocity samples from behind a cylinder at Re = 100 and nothing about the cylinder, the inlet or the pressure. It finds</p>
<ul><li>\(\nu\) = {{wake.clean.nu|5}} from clean data (true value 0.01),</li>
<li>\(\nu\) = {{wake.noisy.nu|5}} with {{wake.noisy.percent}} % noise,</li>
<li>the pressure field with a relative error of {{wake.clean.p|%}}. Its level at each instant stays unknown, because only the gradient of \(p\) is in the equations.</li></ul>
<p>A conventional route would need the full domain, all boundary conditions and an optimisation loop around the solver. The setup follows Raissi and co-authors [[raissi2]]. Hidden fluid mechanics takes the idea further and recovers velocity and pressure from pictures of dye [[hfm]].</p>
<h2>Be honest about the competition</h2>
<p>When a cheap forward model exists, classical least squares is hard to beat. For the fin, with and without sensor noise, the two methods give</p>
<div class="scroll"><table class="stack"><thead><tr><th>Noise</th><th class="n">PINN</th><th class="n">Least squares with the exact solution</th></tr></thead><tbody data-rows="inverse"></tbody></table></div>
<p class="small">Mean ± standard deviation of the estimated m over {{inverse.repeats}} noise samples; the true value is 2.</p>
<div class="key"><b>Use a PINN when</b><p>the data are scattered or incomplete, boundary conditions are unknown, or several fields are coupled and only some are measured. Always ask whether the data determine the unknown at all: no method can recover what the measurements do not contain.</p></div>`,
  quiz: [{ q: 'What has to be added to a forward PINN to identify an unknown viscosity?', a: ['An adjoint solver', 'A trainable number for ν and a data term in the loss', 'A finer mesh'], right: 1, why: 'Automatic differentiation already gives the gradient with respect to ν.' }],
},
];
