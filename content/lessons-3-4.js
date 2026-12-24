// Levels 3 and 4: making PINNs work, and research topics.
const t = String.raw;

export default [
{
  id: 'failures', level: 3, title: 'Why training fails', minutes: 9,
  body: t`
<p class="lead">When a PINN gives a wrong answer, the network is usually able to represent the right one. The optimiser did not find it [[krishnapriyan]]. Four causes explain most failures.</p>
<h3>1. Spectral bias</h3>
<p>Networks trained by gradient descent learn slow variations first and fast ones last [[spectral]]. Boundary layers, shocks and short waves suffer.</p>
<div class="panel" data-lab="waves"></div>
<h3>2. Unbalanced loss terms</h3>
<p>The residual contains second derivatives. For a wave of frequency \(k\) its gradient is of order \(k^4\), against order 1 for the boundary term. Descent then reduces the residual and neglects the boundary, so the network settles on a solution of the equation with the wrong boundary values [[pathologies]] [[ntk]].</p>
<h3>3. Poor conditioning</h3>
<p>The differential operator makes the loss landscape long and narrow. First-order optimisers crawl along the valley floor. This is the same trouble that a badly conditioned stiffness matrix gives to a simple iterative solver.</p>
<h3>4. Information does not spread</h3>
<p>\(\hat u=\) constant has zero residual for many equations. The true solution has to travel inwards from the boundary or forwards from the initial condition. If it does not, large regions sit in a trivial state [[r3]]. In time-dependent problems late times may “converge” to a wrong state before early times are right [[causal]].</p>
<h2>Sharp layers</h2>
<p>Convection-diffusion at high Péclet number is the classic test. Central differences wiggle when the cell Péclet number exceeds 2. A PINN shows no wiggles, but it may miss the layer altogether, because few points fall into it.</p>
<div class="panel" data-lab="layer"></div>
<div class="key"><b>Diagnosis table</b><p>Boundary values wrong: balance or hard conditions. Smooth but wrong inside: conditioning, use a better optimiser. Details missing: spectral bias, use Fourier features or subdomains. Good at the start and wrong later: causality.</p></div>`,
  quiz: [{ q: 'Your PINN satisfies the equation well but the wall temperature is off by 20 %. What is the first thing to try?', a: ['More layers', 'Raise the boundary weight or build the condition in', 'Fewer points'], right: 1, why: 'This is the signature of unbalanced loss terms.' }],
},
{
  id: 'balance', level: 3, title: 'Scaling and loss balancing', minutes: 7,
  body: t`
<p class="lead">Most rescue methods become unnecessary if the problem is scaled well. Do that first.</p>
<h3>Scale the problem</h3>
<ol><li>Use non-dimensional variables, so that inputs and outputs are of order one.</li><li>Map each input to [−1, 1] in the first layer.</li><li>Divide each residual by the size of its largest term.</li></ol>
<p>The heat exchanger shows why. It is 100 mm long and 2 mm high. In \(X=x/L,\ Y=y/H\) the energy equation of the water becomes</p>
$$P\,\frac{u}{U}\,T_X = T_{YY} + \Big(\frac HL\Big)^2 T_{XX},\qquad P=\frac{UH^2}{\alpha L}$$
<p>with \(P = 2.8\) and \((H/L)^2 = 4\cdot10^{-4}\). All terms are visible, and none explodes.</p>
<p>Where materials meet, give their residuals the same unit too. In the exchanger the steel conducts 27 times better than the water, so its residual is multiplied by 27: then one unit means the same lost heat on both sides.</p>
<h3>Balance the terms</h3>
<p>If one weight will not do, let the gradients decide. A common rule updates each weight \(\lambda_i\) so that all terms pull equally hard:</p>
$$\hat\lambda_i = \frac{\sum_k \lVert\nabla_\theta L_k\rVert}{\lVert\nabla_\theta L_i\rVert},\qquad \lambda_i \leftarrow \alpha\lambda_i + (1-\alpha)\hat\lambda_i$$
<p>with \(\alpha = 0.9\), updated every 1,000 steps or so [[expert]]. An alternative takes the weights from the eigenvalues of the neural tangent kernel [[ntk]].</p>
<h3>Or remove the terms</h3>
<p>Hard boundary conditions, a stream function for continuity or the energy form all delete terms from the loss. A term that is not there needs no weight.</p>
<div class="key"><b>In our cases</b><p>Every case uses non-dimensional variables, residuals of order one, and one fixed weight of 10 on boundary and data terms. No adaptive weights were needed.</p></div>`,
  quiz: [{ q: 'What should you do before trying adaptive loss weights?', a: ['Make the equations non-dimensional', 'Double the number of layers', 'Switch to ReLU'], right: 0, why: 'Bad scaling is the most common cause of unbalanced terms and the easiest to remove.' }],
},
{
  id: 'sampling', level: 3, title: 'Where to put the points', minutes: 7,
  body: t`
<p class="lead">Collocation points play the part of mesh refinement. They can move during training at no cost.</p>
<h3>Fixed patterns</h3>
<p>Uniform random, Latin hypercube or Sobol points for simple problems. More points near walls and in wakes, as you would refine a mesh. In the cylinder case 40 % of the points lie within 1.4 diameters of its surface.</p>
<h3>Stretched coordinates</h3>
<p>If you know where a layer sits, give the network a coordinate that opens it up, and spread the points evenly in that coordinate. It is the counterpart of a graded mesh. <a href="#case-exchanger">Case 5</a> uses a logarithm at each inlet.</p>
<h3>Residual-based sampling</h3>
<p>Draw new points with a probability that grows with the residual \(\varepsilon(x)=|r(x)|\). The method called RAD uses [[sampling]]</p>
$$p(x) \propto \frac{\varepsilon^k(x)}{\mathbb E[\varepsilon^k]} + c$$
<p>with \(k=1,\ c=1\) as a good default. It works in three lines: draw a large pool, compute the residuals, choose from the pool with these weights. Cases 2, 3, 5 and 6 do this. RAR instead keeps the old points and adds the worst new ones [[deepxde]].</p>
<h3>A warning from the cavity</h3>
<p>At the two upper corners of the lid-driven cavity the velocity jumps, and the exact stress is infinite. Residual-based sampling alone chases this singularity. In our first runs each new draw landed closer to the corners than the last, the loss jumped back up, and the training started over. Two changes cured it: the residual is damped close to the corners, and a fixed share of the points covers all distances from them, from 0.3 down to 0.001. A finite volume mesh meets the same singularity, but hides it inside one cell.</p>
<div class="key"><b>Remember</b><p>Adaptive sampling helps when the difficulty is a layer. It hurts when the difficulty is a singularity.</p></div>`,
  quiz: [{ q: 'In RAD, what does the constant c do?', a: ['Removes all points with small residuals', 'Keeps some points everywhere, also where the residual is small', 'Sets the number of points'], right: 1, why: 'A larger c brings the density closer to uniform.' }],
},
{
  id: 'optimisers', level: 3, title: 'Optimisers: the biggest lever', minutes: 9,
  body: t`
<p class="lead">For small and medium PINNs a better optimiser gains more accuracy than a better architecture. This is a fairly recent insight and it changes what a laptop can do.</p>
<h3>From BFGS to self-scaled BFGS</h3>
<p>BFGS keeps an estimate \(H\) of the inverse Hessian and corrects it after each step \(s=\theta_{k+1}-\theta_k\), \(y=\nabla L_{k+1}-\nabla L_k\):</p>
$$\begin{aligned} H_{k+1} ={}& \frac{1}{\tau_k}\Big(H_k - \frac{H_k y\,y^T H_k}{y^T H_k y}\\ &\quad + (y^T H_k y)\,v v^T\Big) + \frac{s s^T}{y^T s}\\ v ={}& \frac{s}{y^T s}-\frac{H_k y}{y^T H_k y}\\ \tau_k ={}& \min\!\Big(1,\frac{y^T s}{s^T H_k^{-1}s}\Big) \end{aligned}$$
<p>With \(\tau_k = 1\) this is plain BFGS. The scaling \(\tau_k<1\) enlarges old curvature information that has become too small. Urbán and co-authors report errors orders of magnitude lower with such methods and networks of only 2 to 3 layers of 20 to 30 neurons [[urban]]. All cases in this course use this update.</p>
<h2>In our cylinder run</h2>
<figure data-chart="cylinder-history"></figure>
<p>Adam handles the first {{cylinder.adam}} steps. The quasi-Newton phase then lowers the loss by a factor of about {{cylinder.gain|0}}, and the drag settles.</p>
<h3>Practical points</h3>
<ul>
<li><b>Double precision.</b> Differences of gradients drown in single-precision noise.</li>
<li><b>Memory.</b> The full matrix needs \(8n^2\) bytes: 90 MB for 3,363 parameters, 0.8 GB for 10,000. Beyond that use L-BFGS, or SOAP, which works with blocks [[soap]].</li>
<li><b>Fixed points between restarts.</b> Changing the points changes the loss. Do it every several hundred steps, not every step.</li>
<li><b>Adam first.</b> From a random start quasi-Newton methods often stop in a poor local minimum.</li>
</ul>
<div class="key"><b>Remember</b><p>If your PINN stalls at an error of 1 % with Adam, change the optimiser before you change the network.</p></div>`,
  quiz: [{ q: 'Why is full-matrix BFGS practical for the cases here but not for a language model?', a: ['The matrix grows with the square of the number of parameters', 'It needs a GPU', 'It works only in one dimension'], right: 0, why: 'A few thousand parameters give a matrix of some tens of megabytes. Billions of parameters would not fit anywhere.' }],
},
{
  id: 'architecture', level: 3, title: 'Architectures and subdomains', minutes: 8,
  body: t`
<p class="lead">A plain tanh network of three to five layers solves a surprising number of problems. Reach for something else when you can name the difficulty.</p>
<h3>Fourier features</h3>
<p>Replace the input \(x\) by sines and cosines of several frequencies:</p>
$$\gamma(x) = \big[\sin(2\pi Bx),\ \cos(2\pi Bx)\big]$$
<p>The frequencies \(B\) are drawn at random with a chosen scale, or fixed for periodic problems. This counters spectral bias [[fourier]]. If the scale is too high, the network fits noise between the points: the lab shows it.</p>
<div class="panel" data-lab="overfit"></div>
<h3>Modified networks</h3>
<p>Extra multiplicative connections from the input to every layer make training more robust [[pathologies]]. Libraries offer them as “modified MLP”.</p>
<h3>One network per region</h3>
<p>Split the domain and give each part its own network, joined by interface conditions (XPINN [[xpinn]]) or by overlapping windows (FBPINN [[fbpinn]]). It is needed where the solution has a kink. In the heat exchanger the temperature gradient jumps by a factor of 27 between water and steel, and three networks are joined by</p>
$$T_{\text{water}} = T_{\text{steel}},\qquad k_{\text{water}}\frac{\partial T_{\text{water}}}{\partial n} = k_{\text{steel}}\frac{\partial T_{\text{steel}}}{\partial n}$$
<p>These are the coupling conditions a conjugate heat transfer solver uses.</p>
<div class="key"><b>Order of attack</b><p>Scale the problem, improve the optimiser, move the points, then change the architecture.</p></div>`,
  quiz: [{ q: 'Why does one smooth network struggle across a steel-water interface?', a: ['Steel is too hot', 'The temperature gradient jumps there, and a tanh network is smooth', 'The equation is nonlinear'], right: 1, why: 'Temperature is continuous but its slope is not. Two networks with interface conditions represent this exactly.' }],
},
{
  id: 'time', level: 3, title: 'Unsteady and turbulent flow', minutes: 8,
  body: t`
<p class="lead">Time is just another input to a PINN. That is elegant, and it is also the source of trouble: the network sees the whole future at once.</p>
<h3>Respect causality</h3>
<p>Split time into slices and let a slice count only when the earlier ones are solved [[causal]]:</p>
$$L = \frac1{N_t}\sum_{i=1}^{N_t} w_i\,L_r(t_i),\qquad w_i = \exp\Big(-\epsilon\sum_{k<i}L_r(t_k)\Big)$$
<h3>March in time</h3>
<p>Train on a short window, use the end as the initial condition of the next, and repeat. It is slower to set up but reliable, and closest to what a CFD code does.</p>
<h3>Vortex shedding, the cautionary tale</h3>
<p>Chuang and Barba trained data-free PINNs on flow past a cylinder in the shedding regime. The result behaved like a steady solution without any shedding, with a drag coefficient of 0.95 against 1.38 from their CFD code, after up to 64 hours on eight A100 GPUs [[chuang]]. Steady flow is also a solution of the equations at this Reynolds number, an unstable one, and nothing in the loss favours the unsteady one.</p>
<p>We did not repeat this forward run. In <a href="#case-wake">case 4</a> the PINN reproduces shedding because it receives velocity data.</p>
<h3>Turbulence</h3>
<ul>
<li><b>Direct simulation:</b> Wang and co-authors report turbulent flows up to Re = 10,000 with a second-order optimiser [[soap]]. This is research, not a routine tool.</li>
<li><b>RANS:</b> the closure problem remains. Data can take the place of a turbulence model [[eivazi]], or a standard model can be added as extra equations.</li>
<li><b>Industrial Reynolds numbers with wall functions:</b> use a conventional solver.</li>
</ul>
<div class="key"><b>Remember</b><p>If the equations allow several solutions, a PINN picks one without telling you. Use physical knowledge or data to select the right one.</p></div>`,
  quiz: [{ q: 'Why can a data-free PINN settle on steady flow past a cylinder at Re = 200?', a: ['The steady flow also satisfies the equations, although it is unstable', 'The time input was missing', 'Vortices violate continuity'], right: 0, why: 'Residual minimisation does not know about stability. A time-marching solver amplifies disturbances and leaves the unstable state.' }],
},
{
  id: 'error', level: 4, title: 'What does a small loss prove?', minutes: 8,
  body: t`
<p class="lead">The loss measures the residual, not the error. The two are linked by the stability of the equation.</p>
<p>For a linear problem \(\mathcal A u = f\) the error \(e=\hat u-u\) obeys \(\mathcal A e = r\). So</p>
$$\lVert \hat u-u\rVert \le C_{\text{stab}}\,\lVert r\rVert$$
<p>The constant depends on the equation and the boundary conditions, not on the network. If it is large, a tiny residual still allows a large error. Mishra and Molinaro turn this into a bound of the form [[mishra]]</p>
$$\underbrace{\lVert\hat u-u\rVert}_{\text{total error}} \;\lesssim\; C_1\,\underbrace{\mathcal E_{\text{train}}}_{\text{root of the loss}} + C_2\,\underbrace{N^{-\alpha}}_{\text{quadrature}}$$
<p>It names the two things to control: how small the loss is at the points, and whether there are enough points for the loss to stand for the integral.</p>
<h2>Three sources of error</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Source</th><th>In a PINN</th><th>In FEM</th></tr></thead><tbody>
<tr><td>Approximation</td><td>Network too small</td><td>Mesh too coarse</td></tr>
<tr><td>Quadrature</td><td>Too few collocation points</td><td>Too few Gauss points</td></tr>
<tr><td>Algebra</td><td>Optimiser stopped early: usually the largest</td><td>Solver tolerance: usually negligible</td></tr>
</tbody></table></div>
<p>The last row is the heart of the matter. FEM has a convergence theorem and a solver that reaches round-off. A PINN has the approximation power but no guarantee that training finds it.</p>
<h2>Watch it go wrong</h2>
<p>Run the preset below with 20 points, then with 100.</p>
<div class="panel" data-lab="overfit"></div>
<div class="key"><b>In practice</b><p>Report the residual on a fresh, dense set of points, and check integral balances: mass flow in and out, force on the body against momentum loss, heat in against heat out.</p></div>`,
  quiz: [{ q: 'Training loss 10⁻¹², and the solution is visibly wrong. Which source of error is likely?', a: ['Quadrature: too few points', 'Algebra: training stopped early', 'Round-off'], right: 0, why: 'The optimiser did its job at the given points. The equation is violated between them.' }],
},
{
  id: 'operators', level: 4, title: 'Neural operators, with and without physics', minutes: 9,
  body: t`
<p class="lead">An operator maps a function to a function: an inlet profile to a flow field, a load to a displacement field. Learning it once gives answers for new functions without training again.</p>
<h3>DeepONet</h3>
<p>The input function \(a\) is sampled at fixed sensors. A branch network turns the samples into coefficients, a trunk network turns the query point into basis functions [[deeponet]]:</p>
$$G(a)(x) \approx \sum_{k=1}^{p} b_k\big(a(s_1),\dots,a(s_m)\big)\;t_k(x)$$
<p>For an FEM user: the trunk learns a reduced basis, the branch learns the coordinates in it.</p>
<h3>Fourier neural operator</h3>
<p>Each layer filters the field in Fourier space with trainable coefficients \(R\) and adds a local linear map [[fno]]:</p>
$$v_{l+1}(x) = \sigma\Big(W v_l(x) + \mathcal F^{-1}\big(R_l\cdot\mathcal F v_l\big)(x)\Big)$$
<p>Fast on regular grids and usable at resolutions other than the training one. Irregular geometry needs extensions.</p>
<h3>Adding the equation</h3>
<p>The residual can join the loss of either. A physics-informed DeepONet can be trained without any solved case [[pideeponet]]. PINO combines coarse data with the residual at higher resolution [[pino]].</p>
<h2>How to choose</h2>
<div class="scroll"><table class="stack"><thead><tr><th>You have</th><th>Consider</th></tr></thead><tbody>
<tr><td>One geometry, one condition</td><td>FVM or FEM</td></tr>
<tr><td>One geometry, measurements, unknowns</td><td>Inverse PINN</td></tr>
<tr><td>A few parameters, many queries</td><td>Reduced-order model, response surface or parametric PINN</td></tr>
<tr><td>Hundreds of runs with varying fields</td><td>DeepONet or FNO</td></tr>
<tr><td>Few runs with varying fields, known equation</td><td>Physics-informed operator</td></tr>
</tbody></table></div>
<p>The papers report speed-ups of up to three orders of magnitude over conventional solvers at evaluation time [[fno]] [[pideeponet]]. The cost of data and training comes on top, and McGreivy and Hakim show how such figures shrink when the baseline is a good solver at equal accuracy [[mcgreivy]].</p>
<p class="small">The course contains no operator-learning run of its own.</p>`,
  quiz: [{ q: 'What is the role of the trunk network in a DeepONet?', a: ['It encodes the input function', 'It provides basis functions of the position x', 'It solves the linear system'], right: 1, why: 'The branch supplies the coefficients, the trunk the basis functions. Their product is summed.' }],
},
{
  id: 'uncertainty', level: 4, title: 'Noise and uncertainty', minutes: 6,
  body: t`
<p class="lead">An inverse PINN returns one number for the viscosity. An engineer also needs to know how far to trust it.</p>
<h3>Where the uncertainty comes from</h3>
<ul><li><b>Measurement noise.</b></li><li><b>Sparse data:</b> several fields fit equally well.</li><li><b>Training:</b> another random start ends elsewhere.</li><li><b>The model:</b> the equation itself may be incomplete.</li></ul>
<h3>Cheap estimates</h3>
<p>Train an <b>ensemble</b> with different starts and resampled data, and report the spread. Case 1 does this for the fin.</p>
<h3>Bayesian PINNs</h3>
<p>Treat the parameters as random variables. With noise levels \(\sigma_u\) and \(\sigma_r\) the posterior is [[bpinn]]</p>
$$\begin{aligned} p(\theta\,|\,D) \propto{}& p(\theta)\,\exp(-\Phi)\\ \Phi ={}& \sum_j\frac{|\hat u(x_j)-u_j|^2}{2\sigma_u^2} + \sum_i\frac{r(x_i)^2}{2\sigma_r^2} \end{aligned}$$
<p>The usual PINN loss is the negative logarithm of this expression. The weight \(\lambda\) between data and equation is then the ratio of two variances, not an arbitrary number. Sampling the posterior, with Hamiltonian Monte Carlo for example, is expensive and limits the method to small networks.</p>
<h3>Choosing the data weight</h3>
<p>With noisy data a heavy data weight makes the network fit the noise. Pick \(\lambda\) so that the remaining misfit matches the known noise level, the discrepancy principle from classical inverse theory.</p>
<div class="key"><b>Remember</b><p>A single number from an inverse PINN is a point estimate. Without a spread or a check on held-out sensors it is not a measurement.</p></div>`,
  quiz: [{ q: 'In the Bayesian reading, what does the weight on the data term stand for?', a: ['The learning rate', 'The ratio of the two noise variances', 'The number of sensors'], right: 1, why: 'Trust in the data and trust in the equation appear as variances of the misfit and of the residual.' }],
},
{
  id: 'fair', level: 4, title: 'Verification and fair comparison', minutes: 8,
  body: t`
<p class="lead">McGreivy and Hakim looked at 76 articles that claim machine learning beats a standard solver for fluid-related equations. In 60 of them, 79 %, the baseline was weak [[mcgreivy]].</p>
<h3>Their two rules</h3>
<ol><li>Compare at equal accuracy or at equal run time.</li><li>Compare with an efficient numerical method, not with a slow one.</li></ol>
<h3>A checklist for your own PINN</h3>
<ul>
<li><b>Verify the reference first.</b> Mesh study, then a published or analytical value.</li>
<li><b>Same problem.</b> Geometry, boundary conditions, Reynolds number and quantity of interest.</li>
<li><b>Count everything.</b> Training time, tuning runs, hardware. State failures.</li>
<li><b>Report integral quantities,</b> not only pictures: drag, peak stress, effectiveness.</li>
<li><b>Report the spread</b> over several random starts.</li>
<li><b>Residual on fresh points,</b> and global balances.</li>
<li><b>Publish the script.</b></li>
</ul>
<h2>How this course follows it</h2>
<p>All runs used the same four-core computer without a GPU. Every reference solution was first checked against a benchmark or an exact value. For rule 1, the <a href="#compare">comparison</a> takes the cheapest conventional run that is at least as accurate as the PINN. The time spent on trial runs while the scripts were written is not included.</p>
<div class="key"><b>Remember</b><p>“1000 times faster” usually means that evaluating a trained network was compared with solving from scratch.</p></div>`,
  quiz: [{ q: 'A paper compares a network of 5 % error with a CFD run of 0.1 % error and reports a 100-fold speed-up. Which rule is broken?', a: ['Equal accuracy or equal run time', 'Efficient baseline', 'None'], right: 0, why: 'A CFD run with 5 % error would use a much coarser mesh and finish far sooner.' }],
},
{
  id: 'frontier', level: 4, title: 'Evidence and open questions', minutes: 8,
  body: t`
<p class="lead">A short, honest map of what is known, for readers who want to contribute.</p>
<h2>What the evidence says</h2>
<ul>
<li><b>Forward problems in 1D to 3D:</b> FEM wins on time and usually on accuracy. Grossmann and co-authors find FEM one to three orders of magnitude faster on the Poisson equation in 2D [[grossmann]].</li>
<li><b>Dimension:</b> the same study sees PINN cost grow little from 2D to 3D. High-dimensional problems are where mesh-based methods run out of memory.</li>
<li><b>Many equations:</b> the PINNacle benchmark covers 22 equations, and different variants lead on different ones [[pinnacle]].</li>
<li><b>Optimisers:</b> second-order methods have moved the limits noticeably [[urban]] [[soap]].</li>
</ul>
<h2>Open questions</h2>
<ul>
<li><b>Guaranteed convergence.</b> When does training reach the accuracy that the network could represent?</li>
<li><b>Large second-order optimisation.</b> Curvature for 10⁵ to 10⁷ parameters at acceptable cost.</li>
<li><b>Choosing among solutions.</b> Stability, bifurcation and entropy conditions are not in the residual.</li>
<li><b>Complex 3D geometry.</b> Sampling and hard constraints on CAD shapes.</li>
<li><b>Conservation.</b> Exact local balance without losing flexibility.</li>
<li><b>Coupling with solvers.</b> Network and mesh sharing the work, each where it is strong.</li>
</ul>
<h2>A research plan that fits on one computer</h2>
<ol><li>Reproduce case 3 and vary only the optimiser. Record the error against time.</li>
<li>Give case 5 the flow rate as an input and compare the curve of effectiveness against NTU with separate FEM runs.</li>
<li>In case 4, remove half of the window or add noise until the viscosity is lost. Where is the limit, and what predicts it?</li></ol>
<div class="key"><b>Further reading</b><p>Start with the review in Nature Reviews Physics [[karniadakis]], the fluid mechanics review [[cai]] and the training guide [[expert]]. The library DeepXDE [[deepxde]] is a good next step from the scripts here.</p></div>`,
  quiz: [{ q: 'In which situation do PINNs have a structural advantage over mesh-based methods?', a: ['2D linear elasticity', 'High-dimensional or data-rich inverse problems', 'Steady heat conduction in a cube'], right: 1, why: 'Low-dimensional forward problems are the home ground of FEM and FVM.' }],
},
];
