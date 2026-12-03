# Theory

This page defines the model that hwbs simulates: its equations, the meaning of each term, and
the choices behind them. Its [Notation](#notation) is the reference for the symbols, with each
symbol's name in the code. [Concepts](concepts.md) describes the same things from the user's
side.

The reasoning behind a choice is in the collapsed boxes headed *Why*.

## The model at a glance

hwbs simulates large-scale brain networks that are heterogeneous in the models assigned to
their nodes, in the numerical methods that approximate the continuous-time models, and in the
time steps these use. Node $i$ evolves in discrete time, with time step $\Delta$ and
$t = k \Delta$, or in continuous time:

$$
x_{i,k+1} = F \left( x_{i,k}, \theta_i, I_{i,k} \right) + \sqrt{\Delta} \, \Sigma_i \, \eta_{i,k},
\qquad
\dot{x}_i(t) = f \left( x_i(t), \theta_i, I_i(t) \right) + \Sigma_i \, \xi_i(t).
$$

It is seen through its observables

$$
y_j(t) = g \left( x_j(t), \theta_j \right),
$$

and driven through its input, whose $m$-th element is

$$
I_{i,m}(t) = h^m_{post} \left(
        \sum_{c \in C_m}
        \sum_{j \in S(c)} w^c_{ij}
        h^c_{pre} \left(
            \pi^c_{src} \left( y_j (t - \tau^c_{ij}) \right),
            \pi^c_{tgt} \left( y_i(t) \right)
        \right)
        + s_{i,m}(t)
    \right)
    + \underbrace{\sigma^{in}_{i,m} \, \eta^{in}_{i,k,m}}_{\text{discrete time only}}.
$$

Where each term is defined:

- $F$, $f$, $\theta_i$: [Node dynamics](#node-dynamics).
- $g$, $y_j$, and the ports: [Observables and ports](#observables-and-ports).
- $C_m$, $S(c)$, $w^c_{ij}$, $\pi^c$, $h^c_{pre}$, $h^m_{post}$: [Input](#input).
- What $y_j(t - \tau^c_{ij})$ means: [Bridging delayed reads](#bridging-delayed-reads).
- $\Sigma_i$, $\eta$, $\xi$, $\sigma^{in}$: [Noise](#noise).
- $s_{i,m}$: [Stimuli](#stimuli).
- What is recorded: [Monitors](#monitors). Where $t = 0$ is, and what precedes it:
  [Time, initial conditions and history](#time-initial-conditions-and-history).

## Nodes and subnetworks

The $N$ nodes of the network are divided into non-overlapping subnetworks. All nodes of a
subnetwork share one model, and one numerical discretization if the model is continuous-time,
while the model parameters $\theta_i$ can vary across them.

## Node dynamics

Each model is defined by its step function $F$ (discrete-time models) or its derivative
function $f$ (dfun; continuous-time models), which depends on the internal state $x_i$, the
parameters $\theta_i$ and the vector-valued input $I_i$. For discrete-time models with time
step $\Delta$ and temporal indexing $k$, where $t = k \Delta$, the dynamics are

$$
x_{i,k+1} = F \left(
        x_{i,k}, \theta_i, I_{i,k}
    \right)
    + \sqrt{\Delta} \, \Sigma_i \, \eta_{i,k},
$$

and for continuous-time models

$$
\dot{x}_i(t) = f \left(
        x_{i}(t), \theta_i, I_{i}(t)
    \right)
    + \Sigma_i \, \xi_i(t).
$$

The noise terms are defined under [State noise](#state-noise).

For discrete-time models, $F$ itself can be probabilistic, allowing models such as Recurrent
State Space Models.

**Inputs.** In the common case of an ODE or SDE model, each input port corresponds to an
additive term in one of the state equations. For a discrete-time RNN trained on experimental or
simulated data, the inputs have to be present in the training data.

**Trained models.** For a trained model, the parameters $\theta_i$ are its static inputs, not
its weights. Where the dependence on the weights needs to be explicit, we write
$F_\psi(x, \theta, \ldots)$, with $\psi$ the weights; usually the subscript is omitted.

## Observables and ports

The model also defines its observation function
$g: \mathbb{R}^{d_x} \times \mathbb{R}^{d_\theta} \to \mathbb{R}^{d_y}$, which transforms its
state $x$ and static parameters $\theta$ into $d_y$ observations. For ODE/SDE models it is
typically the identity on the system states. As for $F$, where the dependence on the weights
needs to be explicit, we write $g_\phi(x, \theta)$, with $\phi$ the weights; usually the
subscript is omitted. The observable vector of node $j$ is

$$
y_j(t) = g \left( x_j(t), \theta_j \right).
$$

It is this, rather than the state $x_j$, that couplings transmit, monitors record and the
history retains (why: [Bridging delayed reads](#bridging-delayed-reads)).

The elements of the input are called **input ports**, and the elements of the observables
**output ports**. Both are named.

## Input

The $m$-th element of the input of node $i$ is

$$
I_{i,m}(t) =  h^m_{post} \left(
        \sum_{c \in C_m}
        \sum_{j \in S(c)} w^c_{ij}
        h^c_{pre} \left(
            \pi^c_{src} \left( y_j (t - \tau^c_{ij}) \right),
            \pi^c_{tgt} \left( y_i(t) \right)
        \right)
        + s_{i,m}(t)
    \right)
    + \sigma^{in}_{i,m} \, \eta^{in}_{i,k,m},
$$

where the last term, the input noise, exists only in discrete time. There $t = k \Delta$, and
the input is written $I_{i,k,m}$.

What the delayed term $y_j (t - \tau^c_{ij})$ means is the subject of the
[next section](#bridging-delayed-reads). The other terms:

- $C_m$ is the set of couplings associated with the $m$-th input, and $S(c)$ the source nodes
  of coupling $c$.
- $w^c_{ij}$ are the weights from $j$ to $i$. Within a coupling, $i$ and $j$ index the target
  and source subnetworks *locally*, so that $w^c_{ij}$ is an entry of the matrix $W^c$ below.
- $\pi^c_{src}: \mathbb{R}^{d_y^{src}} \to \mathbb{R}$ and
  $\pi^c_{tgt}: \mathbb{R}^{d_y^{tgt}} \to \mathbb{R}$ apply a linear reduction to the
  observable vector of the source and of the target model respectively: the selection of a
  single output port, or a weighted sum over several of them. Being linear, they commute with
  the resampling of the next section, so it does not matter whether they are applied before or
  after it. The target term $\pi^c_{tgt}(y_i(t))$ needs no resampling: it is evaluated at the
  target's own current time, which is always on its own grid.
- $h^c_{pre}$ is the presynaptic transformation, useful e.g. for Kuramoto's sine coupling.
- $\tau^c_{ij}$ are the time delays from $j$ to $i$.
- $h^m_{post}$ is the postsynaptic transformation, often the identity.
- $s_{i,m}(t)$ is an external stimulus, a known function of time (see [Stimuli](#stimuli)). It
  is zero unless one is given.
- $\sigma^{in}_{i,m} \, \eta^{in}_{i,k,m}$ is the input noise (see [Input noise](#input-noise)).
  It is added *outside* $h^m_{post}$.

Many often used forms of coupling do not use the target variable and contain no presynaptic
transformation apart from variable selection, $h^c_{pre}(a, b) = a$. Then the input simplifies
to

$$
I_{i,m}(t) = h^m_{post} \left(
        \sum_{c \in C_m}
        \sum_{j \in S(c)} w^c_{ij} \pi^c_{src} \left( y_j (t - \tau^c_{ij}) \right)
        + s_{i,m}(t)
    \right),
$$

plus the input noise in discrete time.

**Couplings and ports.** A coupling links a source subnetwork to a target subnetwork, including
the special case where the source is the target (an intra connection). A coupling is described
by its connectivity matrix $W^c \in \mathbb{R}^{n_{tgt} \times n_{src}}$, its time delay matrix
$D^c$ (which can be zero), its source and target port selections $\pi^c_{src}$ and
$\pi^c_{tgt}$, its presynaptic transformation $h^c_{pre}$, and the interpretation of the delayed
term ([Bridging delayed reads](#bridging-delayed-reads)). The postsynaptic transformation is a
property of the input port, not of the coupling, since several couplings can target the same
input port. It is configured per subnetwork, so two subnetworks running the same model may set
it differently; the same holds for the input noise.

## Bridging delayed reads

What does the term $y_j (t - \tau^c_{ij})$ mean? The source nodes $j$ can belong to
discrete-time or continuous-time subnetworks. On a discrete-time subnetwork the term is not
well defined. On a continuous-time subnetwork the delayed time might not align with the
discretization grid.

- **Discrete-time source:** defining the term is not a matter of numerical approximation but a
  modeling choice, and the user has to be given the option to choose the appropriate one.
- **Continuous-time source:** the meaning is clear in principle, since the term is well defined
  on the underlying continuous trajectory. The grid misalignment is a matter of numerical
  methods rather than of modeling.

The term interpreted is the observable $y_j$, not the state $x_j$: the resampling is applied
after the observation function, not before it.

??? note "Why the observable, not the state"
    The observable is what the coupling actually transmits. For a trained model the state is a
    latent vector whose linear combinations need not correspond to anything, so averaging or
    interpolating two latent states and decoding the result is not a meaningful operation,
    while doing the same to two decoded observables is. It also means that only the
    observables, not the full states, have to be retained as history.

### The bridges

- **Rounding** the time down, up, or to the nearest grid point (`floor`, `ceil`, `nearest`).
- **Linear interpolation** between neighboring grid points (`linear`).
- **Averaging** $y_j$ over a given window $T_w$ (`mean`), that is

    $$
    y_j (t - \tau^c_{ij}) \equiv \frac{1}{n_w} \sum_{l = k_{src} - n_w + 1}^{k_{src}} {y_{j,l}}
    $$

    where $y_{j,l} = g(x_{j,l}, \theta_j)$,
    $k_{src} = \lfloor (t - \tau^c_{ij} ) / \Delta_{src} \rfloor$ is the index on the *source*
    grid, and $n_w = \max \left( 1, \lfloor T_w / \Delta_{src} \rfloor \right)$.

    The window is half-open, covering the $n_w$ source samples at times in
    $\left( (k_{src} - n_w) \Delta_{src},\, k_{src} \Delta_{src} \right]$. With the default
    $T_w = \Delta_{tgt}$, the windows of consecutive target steps tile the source samples
    exactly: none is skipped and none counted twice. For other $T_w$ they may overlap or leave
    gaps, and for $T_w < \Delta_{src}$ the average degenerates to rounding down.

    This choice makes sense when the dynamics of the target subnetwork is slower than that of
    the source subnetwork and $\Delta_{tgt} \gg \Delta_{src}$, and we want to prevent aliasing
    by setting $T_w = \Delta_{tgt}$. That is also the default; $T_w$ is otherwise free and
    given by the user.

### Timing and causality

The inputs are evaluated at the left endpoint of the step: when computing (discrete-time or
discretized) step $k+1$, the inputs are those of step $k$, held fixed across the internal
stages of a multi-stage integrator. This is a statement about the step, not about
$\tau^c_{ij}$, which may well be zero; a zero delay means the source is read at the same
simulated time $t_k$.

Whichever bridge is chosen, the value it delivers must be stamped no later than that left
endpoint $t_k$: no step is ever driven by a source value from its own future. Rounding up or to
the nearest grid point can break this when the source subnetwork is the slower one and the
delay is short, and that combination is rejected rather than silently reinterpreted.

??? note "Why linear interpolation across a slower source is causal"
    Linear interpolation across a slower source *reads* a sample lying ahead of $t_k$, even
    though the value it returns does not lie ahead. Consider coupled slow
    ($\Delta_{slow} = 10$) and fast ($\Delta_{fast} = 1$) systems, the brackets below denoting
    simulated time rather than a step index. At $t = 11$, the fast system steps with

    ```
    interpolate(y_slow[10], y_slow[20], 11), x_fast[11] -> x_fast[12]
    ```

    The interpolant is evaluated at $t = 11$, so what enters the step is stamped $11$, not
    $20$. And `y_slow[20]` is itself available because the slow system produced it when it
    stepped at $t = 10$, an earlier step than this one: it lies ahead in simulated time but not
    in computation order, being determined entirely by information available at $t = 10$. No
    information travels backwards in time.

    This needs no assumption about the order in which subnetworks are advanced within one step
    of the finest grid either: a fast step that lands on a slow grid point reads that grid
    point directly and needs no interpolation at all.

## Noise

There are two distinct noise terms, state noise and input noise. They are not interchangeable,
and they do not have the same units. Each is indexed by what it acts on: state noise by state
variable, input noise by input port. State noise is set by naming a state variable, never an
input port, even one named like a state variable, so a model may name its ports freely.

For discrete-time models, $F$ itself can also be probabilistic. That is a third source of
stochasticity, internal to the model and not configured here.

### State noise

State noise enters the state equation ([Node dynamics](#node-dynamics)), and is available for
both discrete-time and continuous-time models. The two noise terms there, $\sqrt{\Delta} \,
\Sigma_i \, \eta_{i,k}$ and $\Sigma_i \, \xi_i(t)$, are the same object written in two
formalisms.

$\Sigma_i \in \mathbb{R}^{d_x \times d_x}$ is the **diffusion coefficient** of node $i$, with
units $[\mathrm{state}] \cdot \mathrm{ms}^{-1/2}$. It is diagonal, so one scalar per state
variable specifies it, and like $\theta_i$ it may vary across the nodes of a subnetwork. What
differs between the formalisms is the random variable, not $\Sigma$:

- $\eta_{i,k}$ is dimensionless, each of its components being an independent
  $\mathcal{N}(0, 1)$ drawn afresh for every node and step;
- $\xi_i(t)$ is standard white noise,
  $\left< \xi_{i,a}(t) \, \xi_{i,b}(t') \right> = \delta_{ab} \, \delta(t - t')$, with units
  $\mathrm{ms}^{-1/2}$. The continuous-time equation is the usual informal shorthand for the
  Itô SDE $dx_i = f(x_i, \theta_i, I_i)\,dt + \Sigma_i \, dB_i$, with $B_i$ the Wiener process.

??? note "Why the explicit $\sqrt{\Delta}$"
    Writing the $\sqrt{\Delta}$ explicitly keeps $\Sigma$ a single object with a single
    dimension across both formalisms, so that noise levels are comparable between subnetworks
    of different formalism and different time step: the noise accumulated over a fixed
    interval of simulated time does not depend on $\Delta$.

    For a model that is intrinsically discrete, such as a trained RNN, $\Delta$ is fixed and
    cannot be varied, so this $\Delta$-invariance is not a limit property but a unit
    convention, adopted for comparability with the rest of the network.

### Input noise

Input noise, $\sigma^{in}_{i,m} \, \eta^{in}_{i,k,m}$, is added to input port $m$
([Input](#input)), outside $h^m_{post}$, and is available **only for discrete-time models**.

- $\eta^{in}_{i,k,m} \sim \mathcal{N}(0, 1)$ is again dimensionless, and drawn independently for
  every node, step and port.
- $\sigma^{in}_{i,m}$ is a **per-step** amplitude in the units of input port $m$, which like
  $\Sigma_i$ may vary across the nodes of a subnetwork. Unlike the state noise, it carries no
  $\sqrt{\Delta}$.

??? note "Why input noise only in discrete time, and without $\sqrt{\Delta}$"
    The continuous-time SDE formalism gives no meaning to a non-linear function of white noise,
    and an input port is in general consumed non-linearly: first by $h^m_{post}$, and then by
    $f$ itself. Only in the special case where $h^m_{post}$ is affine and the port enters its
    state equation additively does input noise reduce to state noise. Rather than carve out that
    exception, continuous-time noise is always written where it is well defined, in the state
    equation.

    Discrete-time models have no such difficulty: $F(x, \theta, I + \sigma^{in} \eta^{in})$ is a
    well-defined random variable for any $F$. They are also the case where input noise is the
    more useful of the two, since a trained RNN's individual states have no clear
    interpretation, unlike the inputs on which it was trained.

    The input noise carries no $\sqrt{\Delta}$ because it exists only for discrete-time models,
    whose $\Delta$ is fixed: there is no $\Delta$-invariance to be had, and no continuous-time
    counterpart to be comparable with.

## Stimuli

A stimulus $s_{i,m}(t)$ is a signal known in advance and exogenous to the network: nothing in
the network feeds back into it. It enters the input the same way in both formalisms, as one
more term of the sum that $h^m_{post}$ transforms, and so is read as the couplings are: at the
left endpoint of the step, $s_{i,m}(t_k)$, held across the stages of a multi-stage integrator.
Several stimuli on one port add up; a port with none has $s_{i,m} = 0$.

A stimulus is a function of the simulated time $t$, on the clock described under
[The clock](#the-clock).

??? note "Why inside $h^m_{post}$"
    A stimulus plays the part of a coupling from a source outside the network, and a port
    treats all its drive alike. It is exactly what a source subnetwork with a prescribed
    trajectory, coupled one-to-one into the port, would deliver. The input noise, by contrast,
    stays outside $h^m_{post}$.

**Sampled stimuli.** A stimulus given as samples, $s_{i,m}$ known only on a grid of its own, is
read at the steps of its target with the same bridges as a delayed source
([The bridges](#the-bridges)): rounding down, linear interpolation, or the average over a
window. Outside its samples it is zero. Unlike a coupling, it has no causality to respect: it
is known in advance, so reading the sample ahead of $t_k$ carries no information backwards.

**Edges.** A stimulus with edges, such as a rectangular pulse, switches at given times. Where
such a time coincides with a point of the target's grid, as it is meant to, the edge is placed
on that point regardless of the rounding of the floating-point times compared.

## Monitors

Activity is extracted by monitors, defined on the observables $y_j$ rather than on the states.
Each optionally reduces over output ports, as $\pi^c$ does for a coupling, averages over time,
and emits. Provided are **Raw** (every sample), **Subsample** (every $\Delta_{mon}$),
**TemporalAverage** (the mean over a window), and **BOLD**, which carries state of its own:
Balloon–Windkessel haemodynamics driven by the reduced signal.

A monitor's **emit interval** $\Delta_{mon}$ and **averaging window** $T_{mon}$ are independent
multiples of the monitored $\Delta$, so windows may overlap or leave gaps; the default
$T_{mon} = \Delta_{mon}$ tiles them exactly. The window also need not be causal: a
**lookahead** $T^{+}_{mon}$ places it relative to the emit time, centering it at half the
window. Couplings cannot look ahead; a monitor can, since its output feeds nothing back into
the dynamics.

## Time, initial conditions and history

### The clock

The simulated time $t$ has its origin at the start of the recording, $t = 0$, so that a
warm-up preceding it runs at $t < 0$, and a simulation continued from where another stopped
continues $t$. Stimuli and the time labels of the recorded output are on this clock.

### Initial conditions and history

For every simulation the initial conditions are given. If time delays are present, a history
of appropriate length is needed as well. By default it is derived from the initial condition,
by taking the system to have rested at that state; it may be given explicitly instead. The
history is a history of the observables $y_j$, not of the states $x_j$, since that is what the
couplings read.

## Notation

Units follow the conventions of the simulator: time in milliseconds, lengths in millimetres,
velocities in mm·ms⁻¹. "Model-dep." marks quantities whose physical units are whatever the model
in question uses for its states, observables or ports. The last column gives the name in the
code, with "—" where there is none.

### Indices and dimensions

| Symbol | Name | Description | Units | Dimensionality | In code |
| --- | --- | --- | --- | --- | --- |
| $N$ | network size | total number of nodes in the network | — | integer | the sum of `Subnetwork(size=...)` |
| $i$ | target node index | the node whose equation is being written; the receiving node of a coupling | — | integer | — |
| $j$ | source node index | the node whose observable is transmitted | — | integer | — |
| $k$ | time index | discrete step on the grid of the subnetwork being advanced, $t = k \Delta$ | — | integer | — |
| $k_{src}$ | source time index | discrete step on the grid of a coupling's *source* subnetwork | — | integer | — |
| $l$ | sample index | source sample inside an averaging window | — | integer | — |
| $m$ | input port index | selects one element of the input vector | — | integer | an input port's name |
| $c$ | coupling label | identifies a single coupling | — | label | one `connect(...)` call; its `name=`, if given |
| $n_{src}$, $n_{tgt}$ | subnetwork sizes | number of nodes in the source / target subnetwork of a coupling | — | integer | `Subnetwork(size=...)` |
| $d_x$ | state dimension | number of state variables of a model | — | integer | `len(model.state_vars)` |
| $d_\theta$ | parameter dimension | number of static per-node parameters | — | integer | `len(model.param_spec)` |
| $d_I$ | input dimension | number of input ports of a model | — | integer | `len(model.input_ports)` |
| $d_y$ | observable dimension | number of output ports of a model; written $d_y^{src}$ / $d_y^{tgt}$ when the two models of a coupling must be distinguished | — | integer | `len(model.output_ports)` |

$d_x$, $d_\theta$, $d_I$ and $d_y$ are properties of a model, hence constant within a
subnetwork but not across them. An unqualified $k$ always refers to the grid of the equation
being written; the $src$ subscript marks the source grid of a coupling, as for $\Delta$.

### Time

| Symbol | Name | Description | Units | Dimensionality | In code |
| --- | --- | --- | --- | --- | --- |
| $t$ | time | continuous simulated time; $t = 0$ at the start of the recording, negative in a warm-up before it | ms | scalar | the `t` of a stimulus; a monitor's `.time` |
| $\Delta$ | time step | step of a subnetwork; written $\Delta_{src}$ / $\Delta_{tgt}$ when the two ends of a coupling must be distinguished | ms | scalar | `Subnetwork(dt=...)`, or the model's `dt` if intrinsic |
| $\tau^c_{ij}$ | delay | conduction delay from $j$ to $i$ along coupling $c$ | ms | scalar, entry of $D^c$ | an entry of `delays=` |
| $D^c$ | delay matrix | the collected $\tau^c_{ij}$ of coupling $c$, indexed $[\mathrm{to}, \mathrm{from}]$ | ms | $\mathbb{R}^{n_{tgt} \times n_{src}}$ | `connect(delays=...)`, or `lengths=` with `velocity=` |
| $T_w$ | averaging window | length of the window of the averaging interpretation; defaults to $\Delta_{tgt}$ | ms | scalar | `window=` of `bridge="mean"` |
| $n_w$ | window length in samples | $\max \left( 1, \lfloor T_w / \Delta_{src} \rfloor \right)$; the same window as $T_w$, counted in source steps | — | integer | — |
| $\Delta_{mon}$ | monitor emit interval | interval between the samples a monitor emits; multiple of the monitored $\Delta$ | ms | scalar | a monitor's `dt=` |
| $T_{mon}$ | monitor window | length of the half-open window averaged into each emitted sample; defaults to $\Delta_{mon}$ | ms | scalar | a monitor's `window=` |
| $T^{+}_{mon}$ | monitor lookahead | how far that window reaches past the emit time; $0$ (causal) by default, half the window for a centered one | ms | scalar | a monitor's `align=`: `"causal"`, `"center"` or a time |

$\tau^c_{ij}$ is commonly given indirectly, as a matrix of tract lengths divided by a conduction
velocity.

### Model

| Symbol | Name | Description | Units | Dimensionality | In code |
| --- | --- | --- | --- | --- | --- |
| $x_i$ | state | internal state of node $i$; written $x_i(t)$ or $x_{i,k}$ | model-dep. | $\mathbb{R}^{d_x}$ | `model.state_vars`; `simulate(init=...)` |
| $\theta_i$ | parameters | static per-node parameters; for trained models these are the static *inputs*, not the weights | model-dep. | $\mathbb{R}^{d_\theta}$ | `Subnetwork(parameters={...})`, declared by `model.param_spec` |
| $F$ | step function | discrete-time update; may itself be probabilistic | model-dep. (state) | $\mathbb{R}^{d_x} \times \mathbb{R}^{d_\theta} \times \mathbb{R}^{d_I} \to \mathbb{R}^{d_x}$ | `DiscreteModel.step` |
| $f$ | dfun | continuous-time derivative | model-dep. (state)·ms⁻¹ | $\mathbb{R}^{d_x} \times \mathbb{R}^{d_\theta} \times \mathbb{R}^{d_I} \to \mathbb{R}^{d_x}$ | `ContinuousModel.dfun` |
| $\psi$ | dynamics weights | trained weights of $F$ or $f$; written $F_\psi$ when explicit, usually omitted | — | model-dep. | held by the trained model |
| $g$ | observation function | maps state and parameters to the observables | model-dep. (observable) | $\mathbb{R}^{d_x} \times \mathbb{R}^{d_\theta} \to \mathbb{R}^{d_y}$ | `observe` |
| $\phi$ | observation weights | trained weights of $g$; written $g_\phi$ when explicit, usually omitted | — | model-dep. | held by the trained model |
| $y_j$ | observables | $y_j = g(x_j, \theta_j)$; the quantity couplings transmit, monitors record, and history retains | model-dep. | $\mathbb{R}^{d_y}$ | `model.output_ports`; `simulate(history=...)` |

### Noise

| Symbol | Name | Description | Units | Dimensionality | In code |
| --- | --- | --- | --- | --- | --- |
| $\Sigma_i$ | diffusion coefficient | state noise amplitude of node $i$; diagonal, may vary across nodes | model-dep. (state)·ms$^{-1/2}$ | $\mathbb{R}^{d_x \times d_x}$ | `Subnetwork.set_state_noise(name, sigma=...)`, one diagonal entry |
| $\eta_{i,k}$ | standard normal | components are independent $\mathcal{N}(0, 1)$, iid over node, step and component | dimensionless | $\mathbb{R}^{d_x}$ | drawn from `simulate(key=...)` |
| $\xi_i(t)$ | white noise | $\left< \xi_{i,a}(t) \, \xi_{i,b}(t') \right> = \delta_{ab} \, \delta(t - t')$ | ms$^{-1/2}$ | $\mathbb{R}^{d_x}$ | drawn from `simulate(key=...)` |
| $B_i$ | Wiener process | appears only in the Itô shorthand $dx_i = f \, dt + \Sigma_i \, dB_i$ | ms$^{1/2}$ | $\mathbb{R}^{d_x}$ | — |
| $\sigma^{in}_{i,m}$ | input noise amplitude | per-step amplitude on input port $m$ of node $i$; may vary across nodes; discrete-time models only | units of port $m$ | scalar, per node and port | `Subnetwork.set_input_noise(port, sigma=...)` |
| $\eta^{in}_{i,k,m}$ | standard normal | $\mathcal{N}(0, 1)$, iid over node, step and port | dimensionless | scalar | drawn from `simulate(key=...)` |

### Coupling

| Symbol | Name | Description | Units | Dimensionality | In code |
| --- | --- | --- | --- | --- | --- |
| $I_i$ | input | input vector of node $i$; $I_{i,m}(t)$ or $I_{i,k,m}$ is its $m$-th element | per port | $\mathbb{R}^{d_I}$ | `model.input_ports` |
| $C_m$ | coupling set | the couplings targeting input port $m$ | — | set of labels | the `connect` calls with that `target=` |
| $S(c)$ | source nodes | the nodes of the source subnetwork of coupling $c$ | — | set of indices | the subnetwork of `source=` |
| $w^c_{ij}$ | weight | connection strength from $j$ to $i$ along coupling $c$ | [port $m$] / [source observable] | scalar | an entry of `weights=` |
| $W^c$ | connectivity matrix | the collected $w^c_{ij}$ of coupling $c$, indexed $[\mathrm{to}, \mathrm{from}]$; its delay counterpart $D^c$ is in the Time table | as $w^c_{ij}$ | $\mathbb{R}^{n_{tgt} \times n_{src}}$ | `connect(weights=...)` |
| $\pi^c_{src}$ | source selection | selects from or reduces the *source* model's observable vector; linear | — | $\mathbb{R}^{d_y^{src}} \to \mathbb{R}$ | `source=` with `reduce_ports=` |
| $\pi^c_{tgt}$ | target selection | the same on the *target* model's observable vector; linear | — | $\mathbb{R}^{d_y^{tgt}} \to \mathbb{R}$ | `ref_port=` |
| $h^c_{pre}$ | presynaptic transformation | combines the delayed source value with the target's own value | — | $\mathbb{R} \times \mathbb{R} \to \mathbb{R}$ | `coupling=`, from `hwbs.coupling` |
| $h^m_{post}$ | postsynaptic transformation | applied to the summed input of port $m$; a property of the port, not of a coupling | — | $\mathbb{R} \to \mathbb{R}$ | `Subnetwork.set_post(port, ...)` |
| $s_{i,m}(t)$ | stimulus | external input to port $m$ of node $i$, a known function of time; summed with the couplings inside $h^m_{post}$; zero where none is given | units of port $m$ | scalar, per node and port | `Subnetwork.set_stimuli(...)`, with stimuli from `hwbs.stimuli` |

### Notes

No glyph above carries two meanings; when extending the notation, check these tables before
taking one.

$\pi^c_{src/tgt}$ is linear, so it can equivalently be given as a coefficient vector over the
output ports of the respective model: one-hot for plain port selection, uniform for a mean,
arbitrary for a weighted mean. That is also how it appears in an implementation, as a choice of
source ports plus a reduction, and its linearity is what lets it commute with the resampling of
[Bridging delayed reads](#bridging-delayed-reads).

$\pi^c$ and $g$ compose rather than compete,
$\pi^c_{src}(y_j) = \pi^c_{src} \left( g(x_j, \theta_j) \right)$, with $g$ belonging to the
model and $\pi^c$ to the coupling.
