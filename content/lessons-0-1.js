// Levels 0 and 1. Text is HTML; \( \) and $$ $$ hold formulas; [[id]] cites content/sources.js;
// {{path|format}} inserts a number from data/results.json; data-lab and data-chart mark live parts.
const t = String.raw;

export default [
{
  id: 'start', level: 0, title: 'What problem are we solving?', minutes: 5,
  body: t`
<p class="lead">Engineers want to know a field: the temperature along a cooling fin, the velocity around a car, the stress in a bracket. A field has a value at every point.</p>
<p>Physics rarely gives the field directly. It gives a rule that ties the value at a point to how the field changes around that point. Such a rule is a <b>differential equation</b>. For a thin metal fin that loses heat to the air, the rule is</p>
$$\frac{d^2T}{dx^2} = m^2\,T$$
<p>\(T\) is how much warmer the fin is than the air, \(x\) runs from the hot base (0) to the tip (1), and \(m\) says how strongly the air cools it. In words: where the fin is warm it loses heat, so the temperature curve has to bend.</p>
<p>The rule alone has many solutions. Two <b>boundary conditions</b> pick one:</p>
<ul><li>\(T(0) = 1\): the base is held at a known temperature.</li><li>\(T'(1) = 0\): no heat leaves through the tip, so the curve is flat there.</li></ul>
<h2>How do we know a guess is right?</h2>
<p>Take any curve \(\hat T(x)\) and put it into the equation. What is left over is called the <b>residual</b>:</p>
$$r(x) = \frac{d^2\hat T}{dx^2} - m^2\,\hat T$$
<p>If \(r\) is zero everywhere and both boundary conditions hold, \(\hat T\) is the solution. If it is not zero, its size says how badly the guess breaks the physics at that point.</p>
<figure data-chart="residual"></figure>
<p>Finite volume, finite element and PINN methods all use this idea. They differ in how the guess is written down and in what they do with the residual.</p>
<div class="key"><b>Remember</b><p>A residual measures how much a guess violates the governing equation. You can compute it without knowing the true solution.</p></div>`,
  quiz: [{ q: 'You have a candidate temperature curve and the fin equation, but not the true solution. What can you compute?', a: ['Its exact error', 'Its residual', 'Neither'], right: 1, why: 'The residual needs only the candidate and the equation. The error needs the true solution, which is usually unknown.' }],
},
{
  id: 'network', level: 0, title: 'A neural network is an adjustable function', minutes: 6,
  body: t`
<p class="lead">Forget brains. For our purpose a neural network is a formula with many knobs that turns numbers into numbers.</p>
<p>The smallest useful network takes \(x\) and returns one number:</p>
$$\hat u(x) = \sum_{j=1}^{n} c_j \tanh(w_j x + b_j) + d$$
<p>Each term is a smooth step. \(w_j\) sets how steep it is, \(b_j\) where it sits and \(c_j\) how tall it is. Add enough steps and you can draw any smooth curve.</p>
<figure data-chart="steps"></figure>
<p>A <b>deep</b> network feeds the result of one row of steps into the next row:</p>
$$\begin{aligned} a^{(1)} &= \tanh(W^{(1)}x + b^{(1)})\\ a^{(2)} &= \tanh(W^{(2)}a^{(1)} + b^{(2)})\\ \hat u &= W^{(3)}a^{(2)} + b^{(3)} \end{aligned}$$
<p>All the \(W\) and \(b\) together are the <b>parameters</b>, written \(\theta\). The networks in this course have between about 300 and 5,000 of them.</p>
<h2>Training</h2>
<p>Training means turning the knobs until a single number, the <b>loss</b>, is small. The loss says how unhappy we are with the current curve. An optimiser computes how the loss changes with each knob (the <b>gradient</b>) and moves all knobs a little downhill, thousands of times.</p>
<p>What the network learns depends only on what we put in the loss. That choice separates ordinary machine learning from a PINN.</p>
<div class="key"><b>If you know FEM</b><p>A finite element solution is also a sum of simple functions with adjustable numbers. There the functions are fixed by the mesh and only their heights are unknown, which gives a linear system for a linear problem. In a network the position and steepness of the functions are unknown too, so even a linear equation becomes a nonlinear optimisation.</p></div>`,
  quiz: [{ q: 'What decides what a network learns during training?', a: ['The number of layers', 'The loss it is asked to reduce', 'The programming language'], right: 1, why: 'Size limits what the network can represent. The loss decides which function it moves towards.' }],
},
{
  id: 'idea', level: 0, title: 'The PINN idea in one page', minutes: 6,
  body: t`
<p class="lead">Let a network play the role of the unknown field, and use the residual of the governing equation as its loss.</p>
<figure data-figure="pinn"></figure>
<p>For the fin, write \(\hat T(x;\theta)\) for the network. Pick points \(x_1,\dots,x_N\) inside the fin, called <b>collocation points</b>, and minimise</p>
$$\begin{aligned} L(\theta) ={}& \underbrace{\frac1N\sum_{i=1}^{N}\big(\hat T''(x_i)-m^2\hat T(x_i)\big)^2}_{\text{the equation}}\\ &+ \lambda\,\underbrace{\big(\hat T(0)-1\big)^2 + \lambda\,\hat T'(1)^2}_{\text{the boundary conditions}} \end{aligned}$$
<p>There is no table of known temperatures in this loss. If it reaches zero, the network satisfies the equation at the points and both boundary conditions, so it is (close to) the solution. This is a <b>physics-informed neural network</b>, the name given in 2017 by Raissi, Perdikaris and Karniadakis [[raissi1]] to an idea that goes back at least to Lagaris and co-authors in 1997 [[lagaris]].</p>
<h2>Try it</h2>
<p>This trains a real network on your device. Press Train and watch the curve move from a random start to the solution.</p>
<div class="panel" data-lab="first"></div>
<div class="key"><b>Remember</b><p>A PINN is a way to solve or fit a known equation. The network stands for the solution, and the equation supplies the loss.</p></div>`,
  quiz: [{ q: 'Where does a forward PINN get its training signal from?', a: ['Many solved simulations', 'The residual of the equation and the boundary conditions', 'Photographs of the flow'], right: 1, why: 'For a forward problem no solved case is needed. Data can be added, but they are optional.' }],
},
{
  id: 'myths', level: 0, title: 'What a PINN is, and what it is not', minutes: 5,
  body: t`
<p class="lead">Many descriptions of PINNs mix them up with other uses of machine learning. These five points set the picture straight. The rest of the course backs each one up.</p>
<h3>“We must modify the Navier-Stokes equations”</h3>
<p><b>No.</b> The governing equations stay exactly as they are. Their residual becomes the loss. You may choose a different but equivalent <em>form</em> (non-dimensional, stream function, first-order system, weak or energy form), as CFD and FEM codes do too. See <a href="#equations">Do the equations change?</a></p>
<h3>“A PINN predicts results from many past simulations”</h3>
<p><b>That is a data-driven surrogate.</b> A plain PINN is trained from zero on one problem, like a solver run. With another inlet velocity it has to be trained again, unless the velocity was an input from the start. See <a href="#surrogates">PINN, surrogate or operator?</a></p>
<h3>“I need OpenFOAM or FEniCS to train it”</h3>
<p><b>Not for a forward problem.</b> The conventional solution is used to check the PINN. It is needed as input only when it stands in for measurements, as in the inverse case.</p>
<h3>“Once trained, PINNs are faster than CFD and FEM”</h3>
<p><b>Usually not for a single forward problem.</b> In our cylinder case OpenFOAM needs {{cylinder.openfoam.seconds|s}} and the PINN {{cylinder.pinn.seconds|s}} on the same computer. Published comparisons point the same way [[grossmann]] [[chuang]]. Evaluating a trained network is fast, but the training belongs to the bill.</p>
<h3>“Then why use them?”</h3>
<p>Because some questions do not suit a conventional solver: finding unknown parameters or hidden fields from scattered measurements, solving over a whole range of parameters at once, or filling gaps in sparse data with physics. There the same loss simply gets another term.</p>
<div class="key"><b>In one sentence</b><p>A PINN is a mesh-free solver and data-fitting tool built on a neural network. It competes with FVM and FEM in how it solves the equations, and with regression in how it uses data.</p></div>`,
  quiz: [{ q: 'A colleague trains a network on 500 finished CFD runs so that it predicts drag for new shapes. Is this a PINN?', a: ['Yes, because the data obey physics', 'No, it is a data-driven surrogate', 'Only if the network is deep'], right: 1, why: 'The equation never appears in the training. It could become physics-informed by adding the residual of the equation to the loss.' }],
},
{
  id: 'autodiff', level: 1, title: 'Exact derivatives from a network', minutes: 6,
  body: t`
<p class="lead">The loss needs \(\hat T''\). A network is a chain of simple operations, so the chain rule gives its derivatives exactly. Doing this by program is called automatic differentiation.</p>
<p>Take one layer, \(a = \tanh(z)\) with \(z = wx + b\). Carry three numbers instead of one through it: the value, the first and the second derivative with respect to \(x\).</p>
$$\begin{aligned} a &= \tanh z\\ a' &= (1-a^2)\,z'\\ a'' &= (1-a^2)\,\big(z'' - 2a\,z'^2\big) \end{aligned}$$
<p>Do the same in the next layer with these three as input, and at the output you have \(\hat u,\ \hat u',\ \hat u''\) to machine precision. There is no step size and no mesh.</p>
<h2>Compared with finite differences</h2>
<p>A difference quotient on a grid of spacing \(h\) has an error that depends on \(h\):</p>
$$\begin{aligned} &\frac{u(x+h)-2u(x)+u(x-h)}{h^2}\\ &\qquad = u''(x) + \frac{h^2}{12}u''''(x) + \dots \end{aligned}$$
<p>Automatic differentiation has no such term. But mind what is exact here: it is the derivative <em>of the network</em>. If the network is a poor approximation of the solution, its exact derivatives are poor too.</p>
<h2>Two different gradients</h2>
<ul><li>\(\partial \hat u/\partial x\): with respect to the <b>inputs</b>. It builds the residual.</li><li>\(\partial L/\partial\theta\): with respect to the <b>parameters</b>. It drives the training.</li></ul>
<p>Frameworks such as PyTorch and JAX give both. The course cases carry the input derivatives forward as above (Taylor mode), which took {{taylor|1}} times less time than nested <code>autograd</code> calls in our test on a network for 2D flow. The C++ program in <a href="#case-fin">case 1</a> does both gradients by hand in about 200 lines.</p>
<div class="key"><b>Consequence</b><p>The activation function must have useful higher derivatives. ReLU has a zero second derivative almost everywhere, so a ReLU network cannot satisfy a second-order equation in strong form. PINNs use tanh, sine or similar smooth functions.</p></div>`,
  quiz: [{ q: 'Why are ReLU networks a poor choice for the strong form of the heat equation?', a: ['They train too fast', 'Their second derivative is zero almost everywhere', 'They need a mesh'], right: 1, why: 'The residual contains second derivatives. A piecewise linear function has none to offer.' }],
},
{
  id: 'firstpinn', level: 1, title: 'Your first PINN, line by line', minutes: 9,
  body: t`
<p class="lead">Forty lines of PyTorch solve the fin. Nothing is hidden in a library.</p>
<div class="code" data-lang="py"><pre><code>import math, torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
m = 2.0

# 1. The network stands for T(x)
net = torch.nn.Sequential(
    torch.nn.Linear(1, 16), torch.nn.Tanh(),
    torch.nn.Linear(16, 16), torch.nn.Tanh(),
    torch.nn.Linear(16, 1))

# 2. Collocation points inside the fin, and the two ends
x = ((torch.arange(50) + 0.5) / 50).reshape(-1, 1).requires_grad_()
base = torch.zeros(1, 1)
tip = torch.ones(1, 1, requires_grad=True)

def slope(f, x):                       # df/dx, exact
    return torch.autograd.grad(f.sum(), x, create_graph=True)[0]

# 3. The loss: residual of T'' = m^2 T plus boundary conditions
def loss():
    T = net(x)
    r = slope(slope(T, x), x) - m**2 * T
    return ((r**2).mean() + 10 * (net(base) - 1).pow(2).sum()
            + 10 * slope(net(tip), tip).pow(2).sum())

# 4. Adam first, then L-BFGS to finish
adam = torch.optim.Adam(net.parameters(), lr=5e-3)
for step in range(2000):
    adam.zero_grad(); f = loss(); f.backward(); adam.step()
lbfgs = torch.optim.LBFGS(net.parameters(), max_iter=500,
    tolerance_grad=1e-12, tolerance_change=1e-14, history_size=50,
    line_search_fn="strong_wolfe")
def closure():
    lbfgs.zero_grad(); f = loss(); f.backward(); return f
lbfgs.step(closure)

# 5. Check against the exact solution
s = torch.linspace(0, 1, 101).reshape(-1, 1)
exact = torch.cosh(m * (1 - s)) / math.cosh(m)
print("largest error", (net(s) - exact).abs().max().item())</code></pre></div>
<p>On the computer used for this course it prints a largest error of <b>{{snippet.error|e}}</b> after {{snippet.seconds|s}}.</p>
<h2>What to notice</h2>
<ul>
<li><b>The equation is one line.</b> To solve another equation you change <code>r</code> and the boundary terms.</li>
<li><b>No mesh and no matrix.</b> The points need no neighbours.</li>
<li><b>No solution data.</b> The exact solution appears only in the check.</li>
<li><b>Two optimisers.</b> Adam gets close, a quasi-Newton method converges. Leave out the L-BFGS part and the error is far larger.</li>
</ul>
<p>The complete case adds hard boundary conditions, the inverse problem and a comparison with finite differences and finite elements: <a href="#case-fin">case 1</a>.</p>`,
  quiz: [{ q: 'You want to solve \\(T\'\' = m^2 T - q\\) with a heat source \\(q\\). What do you change?', a: ['The network', 'The residual line', 'The optimiser'], right: 1, why: 'Only r changes, to T\'\' − m²T + q. Network, points and training stay the same.' }],
},
{
  id: 'boundary', level: 1, title: 'Boundary conditions: soft, hard, natural', minutes: 7,
  body: t`
<p class="lead">Without boundary conditions a PINN happily finds \(T = 0\), which satisfies the fin equation perfectly. How you impose them has a large effect on accuracy.</p>
<h3>Soft: a penalty in the loss</h3>
$$L = L_{\text{eq}} + \lambda_b \frac1{N_b}\sum_k \big(\hat u(x_k) - g(x_k)\big)^2$$
<p>Simple and general: it works for any condition on any shape. The price is a weight \(\lambda_b\) to choose, and conditions that hold only approximately.</p>
<h3>Hard: built into the formula</h3>
<p>Write the solution as a part that satisfies the condition plus a part that vanishes there:</p>
$$\hat u(x) = g(x) + D(x)\,N(x;\theta)$$
<p>with \(D = 0\) on the boundary. For the fin, \(\hat T = 1 + x\,N(x)\) gives \(\hat T(0)=1\) for any weights. The boundary term disappears from the loss. For complex shapes \(D\) can be an approximate distance function [[sukumar]]. This is the older idea of Lagaris [[lagaris]].</p>
<h3>Natural: hidden in the weak or energy form</h3>
<p>In the energy form of elasticity, traction conditions come out of the minimisation without any extra term, exactly as in FEM. Only displacement conditions have to be imposed. <a href="#case-plate">Case 6</a> uses this: the free edge of the hole appears nowhere in the code.</p>
<h2>Numbers from the fin case</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Conditions</th><th class="n">After Adam</th><th class="n">After quasi-Newton</th></tr></thead><tbody>
<tr><td>Soft, weight 10</td><td class="n">{{fin.soft.max_error_after_adam|e}}</td><td class="n">{{fin.soft.max_error|e}}</td></tr>
<tr><td>Hard at the base</td><td class="n">{{fin.hard.max_error_after_adam|e}}</td><td class="n">{{fin.hard.max_error|e}}</td></tr></tbody></table></div>
<p class="small">Largest error of T, same network and points.</p>
<div class="key"><b>CFD translation</b><p>No-slip walls and inlets are Dirichlet conditions: hard if the shape allows it, soft otherwise. A zero-gradient outlet is a loss term on \(\partial u/\partial x\). Pressure is known only up to a constant, so pin it at one point or at the outlet.</p></div>`,
  quiz: [{ q: 'With \\(\\hat T = 1 + x N(x)\\), what is \\(\\hat T(0)\\) before any training?', a: ['Random', 'Exactly 1', 'Zero'], right: 1, why: 'The factor x removes the network at x = 0, whatever its weights are.' }],
},
{
  id: 'training', level: 1, title: 'Training: points, steps and when to stop', minutes: 7,
  body: t`
<p class="lead">Training replaces the linear solver. It has settings of its own, and a loss curve takes the place of the residual history you know from CFD.</p>
<h3>Points</h3>
<p>Collocation points are quadrature points for the loss, not a mesh. Enough of them are needed so that the equation cannot be broken unnoticed between them. A common habit is to draw new points now and then, which stops the network from fitting a fixed set.</p>
<h3>Adam</h3>
<p>A first-order method that keeps a running average of the gradient and scales each parameter by the typical size of its gradient:</p>
$$\theta \leftarrow \theta - \eta\,\frac{\hat m}{\sqrt{\hat v}+\epsilon}$$
<p>Robust from any start and slow at the end. The step size \(\eta\) is usually 10⁻³ to 10⁻² at first and then lowered.</p>
<h3>Quasi-Newton (BFGS, L-BFGS)</h3>
<p>Builds an estimate \(H\) of the inverse Hessian from past gradients and steps along \(-H\nabla L\). Close to a minimum it is far faster. It needs the full loss, not random batches, and double precision.</p>
<h2>See the difference</h2>
<div class="panel" data-lab="optimiser"></div>
<h2>When is it converged?</h2>
<ul><li>The loss has stopped falling <em>and</em> the quantity you want (drag, peak stress) has stopped changing.</li>
<li>A fresh set of points gives about the same loss. If it is much larger, the network has fitted the points and not the equation.</li>
<li>Another random start gives the same answer.</li></ul>
<div class="key"><b>Remember</b><p>A small loss is evidence, not proof. The lesson on <a href="#error">what a small loss proves</a> explains why.</p></div>`,
  quiz: [{ q: 'The loss at the training points is 10⁻⁸, at fresh points 10⁻². What happened?', a: ['The equation is wrong', 'The network fitted the points, not the equation between them', 'Nothing, this is normal'], right: 1, why: 'Use more points or draw new ones during training. The lab preset “Zero loss, wrong answer” shows this.' }],
},
];
