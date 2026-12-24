// The six solved cases. {{...}} is filled from data/results.json.
const t = String.raw;
const steps = (extra, folder, note = '') => t`<div class="code"><pre><code>${extra}
unzip ${folder}.zip && cd ${folder}
./run_all.sh</code></pre></div>${note}`;
const pip = 'python3 -m venv ~/pinn && . ~/pinn/bin/activate\npip install torch scipy matplotlib';

export const CASES = [
{
  id: 'fin', folder: '01-fin', kind: 'Heat conduction, 1D', title: 'Cooling fin: five ways in one line of physics',
  alt: 'Temperature along a cooling fin: exact solution, sensors and network',
  short: 'Exact, finite differences, finite elements, PINN, inverse PINN and a data-only network. Python and plain C++.',
  lead: 'The smallest useful problem. It has an exact solution, trains in seconds, and shows every idea of the course.',
  noHistory: true, lab: 'first',
  body: t`
<h2>The problem</h2>
$$T'' = m^2 T,\quad T(0)=1,\quad T'(1)=0$$
$$T = \frac{\cosh m(1-x)}{\cosh m},\qquad q = m\tanh m$$
<p>Here \(m = 2\). \(q\) is the heat flow into the fin, the number a designer wants.</p>
<h2>Forward solution</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Method</th><th class="n">Unknowns</th><th class="n">Largest error</th><th class="n">Time</th></tr></thead><tbody>
<tr><td>Finite differences, 2,560 cells</td><td class="n">2,561</td><td class="n">{{fin.fdm.max_error|e}}</td><td class="n">{{fin.fdm.ms|2}} ms</td></tr>
<tr><td>Linear finite elements, 2,560</td><td class="n">2,561</td><td class="n">{{fin.fem.max_error|e}}</td><td class="n">{{fin.fem.ms|2}} ms</td></tr>
<tr><td>PINN, soft conditions</td><td class="n">{{fin.parameters}}</td><td class="n">{{fin.soft.max_error|e}}</td><td class="n">{{fin.soft.seconds|s}}</td></tr>
<tr><td>PINN, base built in</td><td class="n">{{fin.parameters}}</td><td class="n">{{fin.hard.max_error|e}}</td><td class="n">{{fin.hard.seconds|s}}</td></tr>
<tr><td>PINN in C++, Adam only</td><td class="n">{{fin.cpp.parameters}}</td><td class="n">{{fin.cpp.max_error|e}}</td><td class="n">{{fin.cpp.seconds|s}}</td></tr></tbody></table></div>
<p>At about the same accuracy the banded solver behind the finite elements is tens of thousands of times faster. The PINN is not slow because it is badly written: it solves a nonlinear optimisation where the others solve one small linear system. What it does show is that a PINN can be accurate, if the optimiser is good.</p>
<h2>Inverse problem: find m from noisy sensors</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Noise</th><th class="n">PINN</th><th class="n">Least squares with the exact solution</th></tr></thead><tbody data-rows="inverse"></tbody></table></div>
<p class="small">Ten sensors, mean ± standard deviation over {{inverse.repeats}} noise samples, true value 2. Both methods are limited by the noise, not by the method.</p>
<h2>Data-only network against PINN</h2>
<figure data-chart="surrogate"></figure>
<p>With m between 1 and 4. The lesson <a href="#surrogates">PINN, surrogate or operator?</a> discusses the result.</p>`,
  run: t`<p>Needs Python with PyTorch and SciPy, and a C++ compiler for the last part.</p>` + steps('sudo apt install g++ python3-venv\n' + pip, '01-fin'),
  next: t`<ul><li>Change <code>--m</code> to 8 and watch the error.</li><li>Run <code>./pinn_fin --check</code>: it compares the hand-written gradient with finite differences.</li><li>Add a heat source to the residual in <code>pinn.py</code>.</li></ul>`,
},
{
  id: 'cavity', folder: '02-cavity', kind: 'CFD, steady flow', title: 'Lid-driven cavity at Re = 100',
  alt: 'Flow speed in a square cavity with a moving lid',
  short: 'The first test of every flow solver: OpenFOAM and PINN against published values.',
  lead: 'A square box of fluid, driven by a lid that slides to the right. Simple to set up, with a singularity in two corners.',
  body: t`
<h2>The problem</h2>
$$\begin{aligned} u u_x + v u_y + p_x - \tfrac1{Re}\nabla^2 u &= 0\\ u v_x + v v_y + p_y - \tfrac1{Re}\nabla^2 v &= 0\\ u_x + v_y &= 0 \end{aligned}$$
<p>\(u = 1\) on the lid, zero on the other walls, \(Re = UL/\nu = 100\).</p>
<h2>Results</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Smallest u on the vertical centre line</th><th class="n">Value</th><th class="n">Time</th></tr></thead><tbody>
<tr><td>1024 × 1024 grid, Marchi and co-authors [[marchi]]</td><td class="n">−0.21404</td><td class="n">–</td></tr>
<tr><td>Table of Ghia and co-authors, 1982 [[ghia]]</td><td class="n">−0.21090</td><td class="n">–</td></tr>
<tr><td>OpenFOAM, {{cavity.cells|0}} cells</td><td class="n">{{cavity.foam.min_u|5}}</td><td class="n">{{cavity.foam.seconds|s}}</td></tr>
<tr><td>PINN, {{cavity.parameters|0}} parameters</td><td class="n">{{cavity.pinn.min_u|5}}</td><td class="n">{{cavity.pinn.seconds|s}}</td></tr></tbody></table></div>
<figure data-chart="cavity"></figure>
<p>Against OpenFOAM the PINN differs by {{cavity.l2_u|%}} in \(u\), {{cavity.l2_v|%}} in \(v\) and {{cavity.l2_p|%}} in \(p\) (relative L2, leaving out a distance of 0.1 around the lid corners).</p>
<h2>The corners</h2>
<p>Where the lid meets the walls the velocity jumps from 1 to 0. No smooth function can do that, and the exact stress is infinite. OpenFOAM hides the jump inside one cell. The PINN needs help in two ways. The residuals are damped within a distance of {{cavity.corner}} of the two corners, and 40 % of the points are spread evenly over all scales around them, from 0.3 down to 0.001. No wall point lies exactly on a corner.</p>`,
  run: t`<p>Needs OpenFOAM and Python with PyTorch.</p>` + steps('sudo apt install openfoam python3-venv\n' + pip, '02-cavity'),
  next: t`<ul><li>Try <code>--reynolds 400</code> and change <code>nu</code> in <code>constant/transportProperties</code> to 0.0025. Ghia’s table has values for it.</li><li>Replace the lid speed by a smooth profile such as 16x²(1 − x)² in both solvers. How much does the error fall?</li></ul>`,
},
{
  id: 'cylinder', folder: '03-cylinder', kind: 'CFD, steady flow', title: 'Flow past a cylinder at Re = 20',
  alt: 'Flow speed around a cylinder in a channel',
  short: 'OpenFOAM, FEniCS and PINN against a benchmark with ten published digits.',
  lead: 'The DFG benchmark 2D-1: a cylinder in a channel, slightly off centre, in steady laminar flow. Drag, lift and pressure drop are known to many digits.',
  body: t`
<h2>The problem</h2>
<p>Channel 2.2 × 0.41, cylinder of diameter 0.1 centred at (0.2, 0.2), parabolic inlet with mean velocity 0.2, \(\nu = 0.001\). In units of diameter and mean velocity the equations are the steady Navier-Stokes equations with \(Re = 20\). All three solvers use the same boundary conditions, with zero pressure and zero normal gradient of velocity at the outlet. FEniCS uses its natural outlet condition, which is nearly the same.</p>
<h2>Results</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Solution</th><th class="n">Drag</th><th class="n">Lift</th><th class="n">Pressure drop</th><th class="n">Time</th></tr></thead><tbody>
<tr><td>Benchmark [[featflow]]</td><td class="n">5.5795</td><td class="n">0.01062</td><td class="n">0.11752</td><td class="n">–</td></tr>
<tr><td>OpenFOAM, {{cylinder.openfoam.cells|0}} cells</td><td class="n">{{cylinder.openfoam.drag|4}}</td><td class="n">{{cylinder.openfoam.lift|5}}</td><td class="n">{{cylinder.openfoam.drop|5}}</td><td class="n">{{cylinder.openfoam.seconds|s}}</td></tr>
<tr><td>FEniCS, {{cylinder.fenics.triangles|0}} triangles</td><td class="n">{{cylinder.fenics.drag|4}}</td><td class="n">{{cylinder.fenics.lift|5}}</td><td class="n">{{cylinder.fenics.drop|5}}</td><td class="n">{{cylinder.fenics.seconds|s}}</td></tr>
<tr><td>PINN, {{cylinder.pinn.parameters|0}} parameters</td><td class="n">{{cylinder.pinn.drag|4}}</td><td class="n">{{cylinder.pinn.lift|5}}</td><td class="n">{{cylinder.pinn.drop|5}}</td><td class="n">{{cylinder.pinn.seconds|s}}</td></tr></tbody></table></div>
<p>The PINN misses the drag by {{cylinder.pinn.dragError|%}}. The lift is 500 times smaller than the drag and comes from a small asymmetry, so its relative error is larger: {{cylinder.pinn.liftError|%}}.</p>
<h2>What made it work</h2>
<ul><li>Non-dimensional variables.</li><li>40 % of the points in a ring around the cylinder.</li><li>Residual-based resampling every 1,000 steps.</li><li>Self-scaled BFGS after a short Adam phase.</li></ul>
<h2>Drag from a network</h2>
$$\begin{aligned} C_D &= \frac{2}{\rho U^2 D}\oint t_x\,ds\\ t_x &= -p\,n_x + 2\mu u_x n_x + \mu(u_y+v_x)n_y \end{aligned}$$
<p>All derivatives come from the network exactly, so no wall-distance interpolation is involved.</p>`,
  run: t`<p>Needs OpenFOAM, FEniCS (legacy) and Python with PyTorch.</p>` + steps('sudo apt install openfoam python3-dolfin python3-venv\n' + pip, '03-cylinder'),
  next: t`<ul><li>Leave out the quasi-Newton phase with <code>--rounds 0 --adam 20000</code> and compare the drag.</li><li>Start Re = 40 from the trained weights of Re = 20.</li></ul>`,
},
{
  id: 'wake', folder: '04-wake-inverse', kind: 'CFD, inverse problem', title: 'Viscosity and pressure from a wake at Re = 100',
  alt: 'Vortices behind a cylinder, reconstructed pressure',
  short: 'The PINN gets scattered velocities from a vortex street and finds the viscosity and the pressure.',
  lead: 'OpenFOAM plays the experiment. The PINN sees velocity at random points behind the cylinder, and must find what was not measured.',
  body: t`
<h2>The problem</h2>
<p>Vortices leave the cylinder at \(Re = 100\). In a window from 1 to 7 diameters downstream we take {{wake.samples|0}} samples \((t, x, y, u, v)\) over 12 time units. Hidden from the PINN: the viscosity, the pressure, the cylinder and all boundary conditions.</p>
$$L(\theta,\nu) = \langle r_u^2 + r_v^2 + r_c^2\rangle + \lambda\,\langle |\hat{\mathbf u}-\mathbf u_{\text{data}}|^2\rangle$$
<p>\(\nu\) is trained together with the weights \(\theta\).</p>
<h2>Results</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Data</th><th class="n">ν found (true 0.01)</th><th class="n">Error of ν</th><th class="n">Pressure error</th><th class="n">Time</th></tr></thead><tbody>
<tr><td>Clean</td><td class="n">{{wake.clean.nu|5}}</td><td class="n">{{wake.clean.nuError|%}}</td><td class="n">{{wake.clean.p|%}}</td><td class="n">{{wake.clean.seconds|s}}</td></tr>
<tr><td>{{wake.noisy.percent}} % noise</td><td class="n">{{wake.noisy.nu|5}}</td><td class="n">{{wake.noisy.nuError|%}}</td><td class="n">{{wake.noisy.p|%}}</td><td class="n">{{wake.noisy.seconds|s}}</td></tr></tbody></table></div>
<p class="small">Pressure error: relative L2 over seven instants, after removing the mean of each. Only the gradient of p is in the equations, so its level is free at every instant.</p>
<h2>The data are sound</h2>
<p>The OpenFOAM run ({{wake.foam.cells|0}} cells, {{wake.foam.seconds|s}} on four cores) sheds vortices at a Strouhal number of {{wake.foam.strouhal|3}} with a mean drag coefficient of {{wake.foam.mean_drag|3}}.</p>
<h2>Why this suits a PINN</h2>
<p>The inlet, the cylinder and the outlet are unknown to the network, so a conventional solver could not even start. The physics links the pressure gradient to the measured velocities, and the network collects this information over the whole window.</p>`,
  run: t`<p>The training data are included, so OpenFOAM is optional: <code>run_all.sh</code> trains on the stored samples. To make the data yourself, run <code>./run_openfoam.sh</code> first. It needs about 2 GB of disk space.</p>` + steps('sudo apt install python3-venv     # and openfoam, to make the data yourself\n' + pip, '04-wake-inverse'),
  next: t`<ul><li>Use fewer samples with <code>--samples 500</code>. When does the viscosity get lost?</li><li>Raise <code>--noise</code> to 0.1.</li><li>Hide \(v\) and give only \(u\). Is the pressure still determined?</li></ul>`,
},
{
  id: 'exchanger', folder: '05-heat-exchanger', kind: 'Heat transfer, coupled', title: 'Counter-flow plate heat exchanger',
  alt: 'Temperature in two water channels and the steel plate between them',
  short: 'Two water channels and a steel plate: FEniCS and three coupled networks against the NTU formula.',
  lead: 'Hot water flows to the right, cold water to the left, and a steel plate separates them. How much heat gets across?',
  body: t`
<h2>The problem</h2>
<p>Channels 2 mm high and 100 mm long, plate 0.5 mm thick, mean velocity 10 mm/s, laminar parabolic profile. Outer walls insulated.</p>
$$P\,\frac{u}{U}T_X = T_{YY} + \beta T_{XX}\ \text{(water)}$$
$$0 = T_{YY} + \beta T_{XX}\ \text{(steel)}$$
$$T,\ k\,T_Y\ \text{continuous at both faces of the plate}$$
<p>\(X = x/L,\ Y = y/H\), \(P = 2.8\), \(\beta = 4\cdot10^{-4}\). One network for each material, joined by the interface conditions.</p>
<h2>Results</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Solution</th><th class="n">Effectiveness</th><th class="n">Nu half way</th><th class="n">Time</th></tr></thead><tbody>
<tr><td>Textbook, fully developed</td><td class="n">{{exchanger.textbook.effectiveness|4}}</td><td class="n">5.385</td><td class="n">–</td></tr>
<tr><td>FEniCS, {{exchanger.fem.unknowns|0}} unknowns</td><td class="n">{{exchanger.fem.effectiveness|4}}</td><td class="n">{{exchanger.fem.nusselt_mid|3}}</td><td class="n">{{exchanger.fem.seconds|s}}</td></tr>
<tr><td>PINN, {{exchanger.pinn.parameters|0}} parameters</td><td class="n">{{exchanger.pinn.effectiveness|4}}</td><td class="n">{{exchanger.pinn.nusselt_mid|3}}</td><td class="n">{{exchanger.pinn.seconds|s}}</td></tr></tbody></table></div>
<p>The PINN’s temperature differs from FEniCS by {{exchanger.rms|%}} of the inlet temperature difference (root mean square).</p>
<h2>Why the textbook value is lower</h2>
<p>The formula \(\varepsilon = NTU/(1+NTU)\) with \(Nu = 140/26 = 5.385\) assumes a developed temperature profile along the whole channel. Near the inlets the thermal layer is thin and heat transfer is better, so the real exchanger does more. As a check, the FEniCS script was run on a channel ten times longer: there it gives Nu = {{exchanger.longNusselt|3}} half way, against 5.385 in the textbook.</p>
<h2>The reference needed care</h2>
<p>On ordinary meshes FEniCS did not settle: {{exchanger.ordinary.0.effectiveness|5}}, {{exchanger.ordinary.1.effectiveness|5}}, {{exchanger.ordinary.2.effectiveness|5}} and {{exchanger.ordinary.3.effectiveness|5}} on four meshes from {{exchanger.ordinary.0.unknowns|0}} to {{exchanger.ordinary.3.unknowns|0}} unknowns. The cause sits in the corner where inlet, water and steel meet. There \(T\) changes like \(r^\lambda\) with</p>
$$\tan^2\!\Big(\frac{\lambda\pi}{2}\Big) = \frac{k_\text{water}}{k_\text{steel}} \;\Rightarrow\; \lambda = 0.12$$
<p>so the gradient is infinite and evenly refined meshes hardly help. With cells halved 25 times towards the corners the value settles at {{exchanger.fem.effectiveness|4}}. The PINN’s {{exchanger.pinn.effectiveness|4}} was closer to that than the finest ordinary mesh, and this is how the problem was found. A disagreement is not always the network’s fault.</p>
<h2>What made the PINN work</h2>
<p><b>A stretched coordinate.</b> Behind each inlet a thermal layer grows from zero thickness, and the heat flux at its start has no upper bound. A mesh is refined there. The networks get \(s\) instead of \(X\), which opens up the first thousandth of the channel:</p>
$$s = \frac{\ln(1+X/\epsilon)}{\ln(1+1/\epsilon)},\qquad \epsilon = 3\cdot10^{-4}$$
<p><b>Residuals in units of heat.</b> The residual in the steel is multiplied by the ratio of the conductivities, 26.7. Otherwise an error that looks small in the steel creates 27 times as much heat as the same number in water.</p>
<p>The same training without the stretching (<code>--stretch 1000</code>) ends at an effectiveness of {{exchanger.plain.hot|4}} on the hot side and {{exchanger.plain.cold|4}} on the cold side. That is up to {{exchanger.plain.miss|%}} off, against {{exchanger.pinn.miss|%}} with it.</p>
<h2>Heat balance</h2>
<p>Hot side and cold side must exchange the same heat. FEniCS: {{exchanger.fem.effectiveness|4}} and {{exchanger.fem.cold_outlet|4}}. PINN: {{exchanger.pinn.effectiveness|4}} and {{exchanger.pinn.cold_outlet|4}}. The difference is a direct measure of how well the PINN conserves energy.</p>`,
  run: t`<p>Needs FEniCS (legacy) and Python with PyTorch.</p>` + steps('sudo apt install python3-dolfin python3-venv\n' + pip, '05-heat-exchanger'),
  next: t`<ul><li>Make the flow rate an input of the networks and draw effectiveness against NTU from one training.</li><li>Replace steel by plastic: set <code>K_WALL = 0.2</code> in <code>problem.py</code>.</li><li>Pretend the plate conductivity is unknown and find it from outlet temperatures.</li></ul>`,
},
{
  id: 'plate', folder: '06-plate-hole', kind: 'Solid mechanics', title: 'Plate with a hole in tension',
  alt: 'Stress in a quarter of a plate with a hole',
  short: 'Stress concentration with FEniCS and with PINNs in energy form and strong form.',
  lead: 'A steel plate with a hole half as wide as the plate, pulled at both ends. The stress at the edge of the hole is more than four times the applied tension.',
  body: t`
<h2>The problem</h2>
<p>Plane stress, quarter model by symmetry: hole radius \(a\) = 20 mm, plate 80 × 200 mm, Poisson’s ratio 0.3. Results are divided by the applied tension \(S\). With \(S\) = 100 MPa a value of {{plate.series|2}} means {{plate.mpa|0}} MPa.</p>
<p><b>FEniCS</b> solves the weak form with quadratic triangles. <b>PINN 1</b> minimises the energy:</p>
$$\Pi = \int_\Omega\tfrac12\boldsymbol\sigma:\boldsymbol\varepsilon\,dA - \int_{x=\ell} S\,u\,ds$$
<p><b>PINN 2</b> works with equilibrium and Hooke’s law at points, with displacements and stresses as outputs:</p>
$$\sigma_{xx,x}+\sigma_{xy,y}=0,\qquad \sigma_{xy,x}+\sigma_{yy,y}=0$$
<h2>Results</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Solution</th><th class="n">Peak stress / S</th><th class="n">Error</th><th class="n">Time</th></tr></thead><tbody>
<tr><td>Series solution, 30 terms (reference)</td><td class="n">{{plate.series|4}}</td><td class="n">–</td><td class="n">–</td></tr>
<tr><td>FEniCS, {{plate.fem.elements|0}} triangles</td><td class="n">{{plate.fem.peak|4}}</td><td class="n">{{plate.fem.error|%}}</td><td class="n">{{plate.fem.seconds|s}}</td></tr>
<tr><td>PINN, energy form</td><td class="n">{{plate.energy.peak|4}}</td><td class="n">{{plate.energy.error|%}}</td><td class="n">{{plate.energy.seconds|s}}</td></tr>
<tr><td>PINN, strong form</td><td class="n">{{plate.strong.peak|4}}</td><td class="n">{{plate.strong.error|%}}</td><td class="n">{{plate.strong.seconds|s}}</td></tr></tbody></table></div>
<p>In this case the PINN comes closer to the reference than the finest mesh, whose triangles follow the round hole with straight edges. Both errors are far below what a design needs, and {{plate.fem.seconds|s}} against {{plate.energy.seconds|s}} still speaks for FEM.</p>
<h2>Checking the reference</h2>
<p>The exact answer for this finite plate has no closed form. The script <code>series.py</code> expands the Airy stress function in terms that satisfy equilibrium and compatibility exactly, and fits the edges. It agrees with FEniCS to four digits.</p>
<p>Published values for a long strip with the same width ratio are slightly lower: Howland’s solution gives 4.316 [[kozera]], and Heywood’s empirical fit 4.25 [[heywood]]. FEniCS on a strip of length 12a still gives 4.348, so the finite length explains almost nothing of the 0.7 % gap to Howland’s 1930 value.</p>
<h2>What the two forms teach</h2>
<ul><li>The energy form needs first derivatives only and no condition on the hole. It looks most like FEM.</li><li>The strong form needs one more loss term for the hole, but it gives stresses directly and works for inverse problems.</li></ul>`,
  run: t`<p>Needs FEniCS (legacy) and Python with PyTorch.</p>` + steps('sudo apt install python3-dolfin python3-venv\n' + pip, '06-plate-hole'),
  next: t`<ul><li>Change <code>WIDE</code> in <code>problem.py</code> to 10. The peak should approach 3.</li><li>Treat Poisson’s ratio as unknown and find it from displacements of the edge.</li></ul>`,
},
];
