# Modeling approach of hwbs

## Description

*hwbs* is a simulation tool for large-scale brain networks, heterogeneous in the models assigned to different nodes, numerical methods used to approximate the continuous-time models, and time steps used to do so.

### Modeling framework

As a first level of organization, the $N$ nodes of the network are divided into non-overlapping subnetworks. On each subnetwork, all nodes share the same model (and numerical discretization if applicable), but the model parameter $\theta$ can vary across the nodes.

Each model is defined by its step function (discrete-time models) or derivative function (dfun; continuous-time models), which depends on the internal states $x_i$, parameters $\theta$, and vector-valued inputs. For discrete-time models with timestep $\Delta$ and temporal indexing $k$ (where $t = k \Delta$), the dynamics are given by

$$
x_{i,k+1} = F \left(
        x_{i,k}, \theta_i, I_{i,k}
    \right)
    + \sqrt{\Delta} \, \Sigma_i \, \eta_{i,k},
$$

and for continuous time models

$$
\dot{x}_i(t) = f \left(
        x_{i}(t), \theta_i, I_{i}(t)
    \right)
    + \Sigma_i \, \xi_i(t).
$$

The two noise terms are the same object written in two formalisms. $\Sigma_i \in \mathbb{R}^{d_x \times d_x}$ is the **diffusion coefficient** of node $i$, with units $[\mathrm{state}] \cdot \mathrm{ms}^{-1/2}$; in v1 it is diagonal, so one scalar per state variable specifies it, and like $\theta_i$ it may vary across the nodes of a subnetwork. What differs between the formalisms is the random variable, not $\Sigma$:

- $\eta_{i,k}$ is dimensionless, each of its components being an independent $\mathcal{N}(0, 1)$ drawn afresh for every node and step;
- $\xi_i(t)$ is standard white noise, $\left< \xi_{i,a}(t) \, \xi_{i,b}(t') \right> = \delta_{ab} \, \delta(t - t')$, with units $\mathrm{ms}^{-1/2}$. The continuous-time equation is the usual informal shorthand for the Itô SDE $dx_i = f(x_i, \theta_i, I_i)\,dt + \Sigma_i \, dB_i$, with $B_i$ the Wiener process.

Writing the $\sqrt{\Delta}$ explicitly keeps $\Sigma$ a single object with a single dimension across both formalisms, so that noise levels are comparable between subnetworks of different formalism and different time step: the noise accumulated over a fixed interval of simulated time does not depend on $\Delta$. 
For a model that is intrinsically discrete, such as a trained RNN, $\Delta$ is fixed and cannot be varied, so this $\Delta$-invariance is not a limit property but a unit convention adopted for comparability with the rest of the network.

**Inputs.** A special, but often used case is that of ODE/SDE models, where each input port corresponds to an additive term in one of the state equations. Another case is that of discrete-time RNN models trained on experimental or simulated data; there, the inputs have to be present in the training data.
For discrete-time models, the function $F$ itself can be probabilistic, allowing models such as Recurrent State Space Models.

Note that for trained RNN models, the parameters $\theta_i$ are considered to be the (static) inputs of the model, not its weights. If the dependence on the weights is needed to be explicit, we use the notation $F_\psi(x, \theta, \ldots)$ with $\psi$ representing the weights. Usually, however, this subscript is omitted.

**Observables.** The model also defines its observation function $g: \mathbb{R}^{d_x} \times \mathbb{R}^{d_\theta} \to \mathbb{R}^{d_y}$, transforming its state $x$ and static parameters $\theta$ to $d_y$ observations.
For ODE/SDE models the observation function is typically identity from the system states.
Similarly to $F$, if the dependence on the weights is needed to be explicit, we write $g_\phi(x, \theta)$ with $\phi$ representing the weights; usually this subscript is omitted.
We write

$$
y_j(t) = g \left( x_j(t), \theta_j \right)
$$

for the observable vector of node $j$. It is this, rather than the state $x_j$, that couplings transmit and monitors record.

In the technical description, the elements of the input are called "input ports" and elements of observations "output ports". They are named.

### Cross-node coupling

The $m$-th element of the input in **continuous time** is:

$$
I_{i,m}(t) =  h^m_{post} \left(
        \sum_{c \in C_m} 
        \sum_{j \in S(c)} w^c_{ij} 
        h^c_{pre} \left(
            \pi^c_{src} \left( y_j (t - \tau^c_{ij}) \right),
            \pi^c_{tgt} \left( y_i(t) \right) 
        \right)
        + s_{i,m}(t)
    \right),
$$

Let's set aside for a moment what the ambiguous term $y_j (t - \tau^c_{ij})$ means and describe everything else first.

The set $C_m$ is the set of couplings associated with $m$-th input, $S(c)$ are the source nodes of coupling $c$, and $w^c_{ij}$ are the weights from $j$ to $i$ — within a coupling, $i$ and $j$ index the target and source subnetworks *locally*, so that $w^c_{ij}$ is an entry of the matrix $W^c$ introduced below. The scalar-valued functions $\pi^c_{src}: \mathbb{R}^{d_y^{src}} \to \mathbb{R}$ and $\pi^c_{tgt}: \mathbb{R}^{d_y^{tgt}} \to \mathbb{R}$ apply a linear reduction to the observable vector of the source and of the target model respectively — the selection of a single output port, or a weighted sum over several of them. Being linear, they commute with the resampling described below, so it does not matter whether they are applied before or after it. The target term $\pi^c_{tgt}(y_i(t))$ needs no resampling: it is evaluated at the target's own current time, which is always on its own grid. Function $h^c_{pre}$ is the presynaptic transformation (useful e.g. for Kuramoto sin coupling), $\tau^c_{ij}$ are the time delays from $j$ to $i$, and $h^m_{post}$ is the post-synaptic transformation (often identity). The term $s_{i,m}(t)$ is an external stimulus, a known function of time described [below](#external-stimuli); it is zero unless one is given.

Many often used forms of coupling do not use the target variable and contain no presynaptic transformation apart from variable selection, $h^c_{pre}(a, b) = a$. Then the input simplifies to

$$
I_{i,m}(t) = h^m_{post} \left(
        \sum_{c \in C_m} 
        \sum_{j \in S(c)} w^c_{ij} \pi^c_{src} \left( y_j (t - \tau^c_{ij}) \right)
        + s_{i,m}(t)
    \right).
$$

Couplings link source subnetwork to target subnetwork, including the special case where source is the target (intra connection). A coupling is described by its connectivity matrix $W^c \in \mathbb{R}^{n_{tgt} \times n_{src}}$, its time delay matrix $D^c$ (can be zero), its source and target port selections $\pi^c_{src}$ and $\pi^c_{tgt}$, its pre-synaptic transformation $h^c_{pre}$, and the interpretation of the delayed term discussed in the next section. The post-synaptic transformation is a property of the input port, not of the coupling link (multiple couplings can target the same input port). It is configured per subnetwork, so two subnetworks running the same model may set it differently; the same holds for the input noise below.

The form of the input in **discrete time** is, with $t = k \Delta$:

$$
I_{i,k,m}  = h^m_{post} \left(
        \sum_{c \in C_m} 
        \sum_{j \in S(c)} w^c_{ij} 
        h^c_{pre} \left(
            \pi^c_{src} \left( y_j (t - \tau^c_{ij}) \right),
            \pi^c_{tgt} \left( y_i(t) \right) 
        \right)
        + s_{i,m}(t)
    \right)
    + \sigma^{in}_{i,m} \eta^{in}_{i,k,m}.
$$

Note that, unlike in continuous-time equations, noise can be assigned to the input. Here $\eta^{in}_{i,k,m} \sim \mathcal{N}(0, 1)$ is again dimensionless and drawn independently for every node, step and port, and $\sigma^{in}_{i,m}$ is a **per-step** amplitude in the units of input port $m$, which like $\Sigma_i$ may vary across the nodes of a subnetwork. Unlike the state noise it carries no $\sqrt{\Delta}$: input noise exists only for discrete-time models, whose $\Delta$ is fixed, so there is no $\Delta$-invariance to be had and no continuous-time counterpart to be comparable with. Note also that it is added *outside* $h^m_{post}$.

### Bridging across models and discretizations

Both the discrete-time and continuous-time forms however contain a problem: what does the term $y_j (t - \tau^c_{ij})$ actually mean? The source nodes $j$ can belong to either discrete-time or continuous-time subnetworks. On the discrete-time subnetworks the term is not well defined. On the continuous-time subnetworks the delayed time might not align with the discretization grid.
Defining its meaning on discrete subnetworks is not a matter of numerical approximation, but rather a modeling choice, and the user has to be given the option to choose the appropriate one. On continuous subnetworks the meaning is clear in principle — the term is well defined on the underlying continuous trajectory — so the grid misalignment noted above is a matter of numerical methods rather than of modeling.

Note that the term to be interpreted is the observable $y_j$, not the state $x_j$: the resampling is applied after the observation function, not before it. The observable is what the coupling actually transmits; and for a trained model the state is a latent vector whose linear combinations need not correspond to anything, so that averaging or interpolating two latent states and decoding the result is not a meaningful operation, while doing the same to two decoded observables is. It also means that only the observables, not the full states, have to be retained as history.

The options are:

- Rounding the time down, up, or to the nearest discretization grid point,
- Linear interpolation between neighboring discretization grid points,
- Averaging $y_j$ over a given window $T_w$, that is

    $$
    y_j (t - \tau^c_{ij}) \equiv \frac{1}{n_w} \sum_{l = k_{src} - n_w + 1}^{k_{src}} {y_{j,l}}
    $$

    where $y_{j,l} = g(x_{j,l}, \theta_j)$, $k_{src} = \lfloor (t - \tau^c_{ij} ) / \Delta_{src} \rfloor$ is the index on the *source* grid, and $n_w = \max \left( 1, \lfloor T_w / \Delta_{src} \rfloor \right)$.
    The window is half-open, covering the $n_w$ source samples at times in $\left( (k_{src} - n_w) \Delta_{src},\, k_{src} \Delta_{src} \right]$. With the default $T_w = \Delta_{tgt}$ the windows of consecutive target steps then tile the source samples exactly: none is skipped and none counted twice. For other $T_w$ they may overlap or leave gaps, and for $T_w < \Delta_{src}$ the whole thing degenerates to rounding down.

    Such a choice makes sense when the dynamics of the target subnetwork is slower than the source subnetwork and $\Delta_{tgt} \gg \Delta_{src}$, and we want to prevent aliasing effects by setting $T_w = \Delta_{tgt}$. This is also the default; $T_w$ is otherwise free and is given by the user.


The inputs are evaluated at the left endpoint of the step: when computing (discrete-time or discretized) step $k+1$, the inputs are those of step $k$, held fixed across the internal stages of a multi-stage integrator. This is a statement about the step, not about $\tau^c_{ij}$, which may well be zero; a zero delay means the source is read at the same simulated time $t_k$.

Whichever interpretation is chosen, then, the value it delivers must be stamped no later than that left endpoint $t_k$: no step is ever driven by a source value from its own future. Rounding up or to the nearest grid point can break this when the source subnetwork is the slower one and the delay is short, and that combination is rejected rather than silently reinterpreted.

Linear interpolation across a slower source deserves a closer look, because it *reads* a sample lying ahead of $t_k$ even though the value it returns does not. Consider coupled slow ($\Delta_{slow} = 10$) and fast ($\Delta_{fast} = 1$) systems, the brackets below denoting simulated time rather than a step index. At $t = 11$, the fast system steps with
```
interpolate(y_slow[10], y_slow[20], 11), x_fast[11] -> x_fast[12]
```
The interpolant is evaluated at $t = 11$, so what enters the step is stamped $11$, not $20$. And `y_slow[20]` is itself available because the slow system produced it when it stepped at $t = 10$, an earlier step than this one: it lies ahead in simulated time but not in computation order, being determined entirely by information available at $t = 10$. No information travels backwards in time. Note also that this needs no assumption about the order in which subnetworks are advanced within one step of the finest grid: a fast step that lands on a slow grid point reads that grid point directly and needs no interpolation at all.



### Further details

#### Summary of the noise handling

There are two distinct noise terms. They are not interchangeable and they do not have the same units.

**State noise** $\Sigma_i$ enters the state equation, and is available for both discrete-time and continuous-time models. It is a diffusion coefficient: units $[\mathrm{state}] \cdot \mathrm{ms}^{-1/2}$, diagonal in v1, possibly varying across nodes.

**Input noise** $\sigma^{in}_{i,m}$ is added to input port $m$, outside $h^m_{post}$, and is available **only for discrete-time models**. It is a per-step amplitude in the units of that port, and like $\Sigma_i$ it may vary across nodes.

The reasoning behind the asymmetry is the following. The continuous-time SDE formalism gives no meaning to a non-linear function of white noise, and an input port is in general consumed non-linearly — first by $h^m_{post}$, and then by $f$ itself. Only in the special case where $h^m_{post}$ is affine and the port enters its state equation additively does input noise reduce to state noise; rather than carve out that exception, continuous-time noise is always written where it is well defined, in the state equation. Discrete-time models have no such difficulty: $F(x, \theta, I + \sigma^{in} \eta^{in})$ is a well-defined random variable for any $F$. They are also the case where input noise is the more useful of the two, since a trained RNN's individual states have no clear interpretation, unlike the inputs on which it was trained.

**Addressing.** Each noise term is indexed by what it acts on: state noise by state variable, input noise by input port.

```python
subnet.set_state_noise('e', sigma=...)      # a state variable; any model
subnet.set_input_noise('iL4E', sigma=...)   # an input port; discrete-time models only
```

`set_state_noise` sets the diagonal entry of $\Sigma_i$ for the named state variable. It never names an input port, even one named like a state variable, so a model may name its ports freely.

Finally, for discrete-time models $F$ itself can be probabilistic, which is a third source of stochasticity, internal to the model and not configured here.

#### External stimuli

A stimulus $s_{i,m}(t)$ is a signal known in advance and exogenous to the network: nothing in the network feeds back into it. It enters the input in both formalisms the same way, as one more term of the sum that $h^m_{post}$ transforms, and so is read as the couplings are: at the left endpoint of the step, $s_{i,m}(t_k)$, held across the stages of a multi-stage integrator. Several stimuli on one port add up; a port with none has $s_{i,m} = 0$.

It is placed inside $h^m_{post}$ because it plays the part of a coupling from a source outside the network, and a port treats all its drive alike. It is exactly what a source subnetwork with a prescribed trajectory, coupled one-to-one into the port, would deliver. The input noise, by contrast, stays outside $h^m_{post}$.

**The clock.** A stimulus is a function of the simulated time $t$, whose origin has to be fixed: $t = 0$ at the start of the recording, so that a warm-up preceding it runs at $t < 0$, and a simulation continued from where another stopped continues $t$. The time labels of the recorded output are on the same clock.

**Sampled stimuli.** A stimulus given as samples, $s_{i,m}$ known only on a grid of its own, is read at the steps of its target with the same interpretations as a delayed source (see [Bridging](#bridging-across-models-and-discretizations)): rounding down, linear interpolation, or the average over a window. Outside its samples it is zero. Unlike a coupling, it has no causality to respect: it is known in advance, so reading the sample ahead of $t_k$ carries no information backwards.

**Edges.** A stimulus with edges, such as a rectangular pulse, switches at given times. Where such a time coincides with a point of the target's grid, as it is meant to, the edge is placed on that point regardless of the rounding of the floating-point times compared.

#### Monitors

Activity is extracted by monitors, defined on the observables $y_j$ rather than on the states: each optionally reduces over output ports as $\pi^c$ does for a coupling, averages over time, and emits. Provided are **Raw** (every sample), **Subsample** (every $\Delta_{mon}$), **TemporalAverage** (the mean over a window), and **BOLD**, which carries state of its own — Balloon–Windkessel haemodynamics driven by the reduced signal.

A monitor's **emit interval** $\Delta_{mon}$ and **averaging window** $T_{mon}$ are independent multiples of the monitored $\Delta$, so windows may overlap or leave gaps; the default $T_{mon} = \Delta_{mon}$ tiles them exactly. The window also need not be causal: a **lookahead** $T^{+}_{mon}$ places it relative to the emit time, centering it at half the window. Couplings cannot look ahead; a monitor can, its output feeding nothing back into the dynamics.


#### Initial conditions and history

For every simulation the initial conditions are given. If time delays are present, a history of appropriate length is needed as well; by default it is derived from the initial condition, by taking the system to have rested at that state, and it may be given explicitly instead. The history is a history of the observables $y_j$, not of the states $x_j$: that is what the couplings read.



## Notation

Units follow the conventions of the simulator: time in milliseconds, lengths in millimetres, velocities in mm·ms⁻¹. "Model-dep." marks quantities whose physical units are whatever the model in question uses for its states, observables or ports.

### Indices and dimensions

| Symbol | Name | Description | Units | Dimensionality |
| --- | --- | --- | --- | --- |
| $N$ | network size | total number of nodes in the network | — | integer |
| $i$ | target node index | the node whose equation is being written; the receiving node of a coupling | — | integer |
| $j$ | source node index | the node whose observable is transmitted | — | integer |
| $k$ | time index | discrete step on the grid of the subnetwork being advanced, $t = k \Delta$ | — | integer |
| $k_{src}$ | source time index | discrete step on the grid of a coupling's *source* subnetwork | — | integer |
| $l$ | sample index | source sample inside an averaging window | — | integer |
| $m$ | input port index | selects one element of the input vector | — | integer |
| $c$ | coupling label | identifies a single coupling | — | label |
| $n_{src}$, $n_{tgt}$ | subnetwork sizes | number of nodes in the source / target subnetwork of a coupling | — | integer |
| $d_x$ | state dimension | number of state variables of a model | — | integer |
| $d_\theta$ | parameter dimension | number of static per-node parameters | — | integer |
| $d_I$ | input dimension | number of input ports of a model | — | integer |
| $d_y$ | observable dimension | number of output ports of a model; written $d_y^{src}$ / $d_y^{tgt}$ when the two models of a coupling must be distinguished | — | integer |

$d_x$, $d_\theta$, $d_I$ and $d_y$ are properties of a model, hence constant within a subnetwork but not across them. An unqualified $k$ always refers to the grid of the equation being written; the $src$ subscript marks the source grid of a coupling, as for $\Delta$.

### Time

| Symbol | Name | Description | Units | Dimensionality |
| --- | --- | --- | --- | --- |
| $t$ | time | continuous simulated time; $t = 0$ at the start of the recording, negative in a warm-up before it | ms | scalar |
| $\Delta$ | time step | step of a subnetwork; written $\Delta_{src}$ / $\Delta_{tgt}$ when the two ends of a coupling must be distinguished | ms | scalar |
| $\tau^c_{ij}$ | delay | conduction delay from $j$ to $i$ along coupling $c$ | ms | scalar, entry of $D^c$ |
| $D^c$ | delay matrix | the collected $\tau^c_{ij}$ of coupling $c$, indexed $[\mathrm{to}, \mathrm{from}]$ | ms | $\mathbb{R}^{n_{tgt} \times n_{src}}$ |
| $T_w$ | averaging window | length of the window of the averaging interpretation; defaults to $\Delta_{tgt}$ | ms | scalar |
| $n_w$ | window length in samples | $\max \left( 1, \lfloor T_w / \Delta_{src} \rfloor \right)$; the same window as $T_w$, counted in source steps | — | integer |
| $\Delta_{mon}$ | monitor emit interval | interval between the samples a monitor emits; multiple of the monitored $\Delta$ | ms | scalar |
| $T_{mon}$ | monitor window | length of the half-open window averaged into each emitted sample; defaults to $\Delta_{mon}$ | ms | scalar |
| $T^{+}_{mon}$ | monitor lookahead | how far that window reaches past the emit time; $0$ (causal) by default, half the window for a centered one | ms | scalar |

$\tau^c_{ij}$ is commonly given indirectly, as a matrix of tract lengths divided by a conduction velocity.

### Model

| Symbol | Name | Description | Units | Dimensionality |
| --- | --- | --- | --- | --- |
| $x_i$ | state | internal state of node $i$; written $x_i(t)$ or $x_{i,k}$ | model-dep. | $\mathbb{R}^{d_x}$ |
| $\theta_i$ | parameters | static per-node parameters; for trained models these are the static *inputs*, not the weights | model-dep. | $\mathbb{R}^{d_\theta}$ |
| $F$ | step function | discrete-time update; may itself be probabilistic | model-dep. (state) | $\mathbb{R}^{d_x} \times \mathbb{R}^{d_\theta} \times \mathbb{R}^{d_I} \to \mathbb{R}^{d_x}$ |
| $f$ | dfun | continuous-time derivative | model-dep. (state)·ms⁻¹ | $\mathbb{R}^{d_x} \times \mathbb{R}^{d_\theta} \times \mathbb{R}^{d_I} \to \mathbb{R}^{d_x}$ |
| $\psi$ | dynamics weights | trained weights of $F$ or $f$; written $F_\psi$ when explicit, usually omitted | — | model-dep. |
| $g$ | observation function | maps state and parameters to the observables | model-dep. (observable) | $\mathbb{R}^{d_x} \times \mathbb{R}^{d_\theta} \to \mathbb{R}^{d_y}$ |
| $\phi$ | observation weights | trained weights of $g$; written $g_\phi$ when explicit, usually omitted | — | model-dep. |
| $y_j$ | observables | $y_j = g(x_j, \theta_j)$; the quantity couplings transmit, monitors record, and history retains | model-dep. | $\mathbb{R}^{d_y}$ |

### Noise

| Symbol | Name | Description | Units | Dimensionality |
| --- | --- | --- | --- | --- |
| $\Sigma_i$ | diffusion coefficient | state noise amplitude of node $i$; diagonal in v1, may vary across nodes | model-dep. (state)·ms$^{-1/2}$ | $\mathbb{R}^{d_x \times d_x}$ |
| $\eta_{i,k}$ | standard normal | components are independent $\mathcal{N}(0, 1)$, iid over node, step and component | dimensionless | $\mathbb{R}^{d_x}$ |
| $\xi_i(t)$ | white noise | $\left< \xi_{i,a}(t) \, \xi_{i,b}(t') \right> = \delta_{ab} \, \delta(t - t')$ | ms$^{-1/2}$ | $\mathbb{R}^{d_x}$ |
| $B_i$ | Wiener process | appears only in the Itô shorthand $dx_i = f \, dt + \Sigma_i \, dB_i$ | ms$^{1/2}$ | $\mathbb{R}^{d_x}$ |
| $\sigma^{in}_{i,m}$ | input noise amplitude | per-step amplitude on input port $m$ of node $i$; may vary across nodes; discrete-time models only | units of port $m$ | scalar, per node and port |
| $\eta^{in}_{i,k,m}$ | standard normal | $\mathcal{N}(0, 1)$, iid over node, step and port | dimensionless | scalar |

### Coupling

| Symbol | Name | Description | Units | Dimensionality |
| --- | --- | --- | --- | --- |
| $I_i$ | input | input vector of node $i$; $I_{i,m}(t)$ or $I_{i,k,m}$ is its $m$-th element | per port | $\mathbb{R}^{d_I}$ |
| $C_m$ | coupling set | the couplings targeting input port $m$ | — | set of labels |
| $S(c)$ | source nodes | the nodes of the source subnetwork of coupling $c$ | — | set of indices |
| $w^c_{ij}$ | weight | connection strength from $j$ to $i$ along coupling $c$ | [port $m$] / [source observable] | scalar |
| $W^c$ | connectivity matrix | the collected $w^c_{ij}$ of coupling $c$, indexed $[\mathrm{to}, \mathrm{from}]$; its delay counterpart $D^c$ is in the Time table | as $w^c_{ij}$ | $\mathbb{R}^{n_{tgt} \times n_{src}}$ |
| $\pi^c_{src}$ | source selection | selects from or reduces the *source* model's observable vector; linear | — | $\mathbb{R}^{d_y^{src}} \to \mathbb{R}$ |
| $\pi^c_{tgt}$ | target selection | the same on the *target* model's observable vector; linear | — | $\mathbb{R}^{d_y^{tgt}} \to \mathbb{R}$ |
| $h^c_{pre}$ | presynaptic transformation | combines the delayed source value with the target's own value | — | $\mathbb{R} \times \mathbb{R} \to \mathbb{R}$ |
| $h^m_{post}$ | postsynaptic transformation | applied to the summed input of port $m$; a property of the port, not of a coupling | — | $\mathbb{R} \to \mathbb{R}$ |
| $s_{i,m}(t)$ | stimulus | external input to port $m$ of node $i$, a known function of time; summed with the couplings inside $h^m_{post}$; zero where none is given | units of port $m$ | scalar, per node and port |

### Notes

No glyph above carries two meanings; when extending the notation, check these tables before taking one.

$\pi^c_{src/tgt}$ is linear, so it can equivalently be given as a coefficient vector over the output ports of the respective model: one-hot for plain port selection, uniform for a mean, arbitrary for a weighted mean. That is also how it appears in an implementation — a choice of source ports plus a reduction — and its linearity is what lets it commute with the resampling of the previous section.

$\pi^c$ and $g$ compose rather than compete, $\pi^c_{src}(y_j) = \pi^c_{src} \left( g(x_j, \theta_j) \right)$, with $g$ belonging to the model and $\pi^c$ to the coupling.