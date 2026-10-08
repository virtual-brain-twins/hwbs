"""
This is an evolving sketch of the desired interfaces for hwbs. It is not intended to be runnable (yet).

The formalism it is meant to express, and the symbols used in the comments below, are those
of docs/modeling.md.

Conventions:
  - time in milliseconds, lengths in millimetres, velocities in mm/ms (1 mm/ms = 1 m/s)
"""


import numpy as np


monitors = None   # fake import
coupling = None   # fake import


class DiscreteModel:
    pass

class ContinuousModel:
    pass


# Recurrent state space model: an example of discrete-time ANN-based model.
# dt is intrinsic to a trained model (its training sampling rate) and read-only.
class RSSM(DiscreteModel):
    pass


# Wilson-Cowan model: example of continuous time model.
class WilsonCowan(ContinuousModel):
    pass


# Collection of connected models of same type are grouped in Subnetwork
class Subnetwork:
    pass


# The complete model is described by a Network, composed of one or more Subnetworks
class Network:
    pass


# Propagation velocity. We will have time delays between nodes (inside and between Subnetworks)
u_prop = 3.0   # mm/ms


# Definition of the first subnetwork (cortical regions) ==================================
model1 = RSSM.from_file("rssm_cortex.npz")

# >>> model1.dt
# 20.0    # ms; fixed at load time, not settable here

# Each model defines its input_ports and output_ports.
# input_ports is where connections can be targeted, and -- for discrete-time models --
#   input noise; they also serve as handles for state noise on the state variable they feed
# output_ports is from where connections can be sourced, and what can be monitored (observables)
# In case of ODE models, both input and output ports correspond to the state variables.
# For trained ANN-based models, inputs and outputs depend on how (on what) the model was trained.

# >>> model1.input_ports
# ('iL3E', 'iL4E')            # corresponds to inputs on which the model is trained
# >>> model1.output_ports
# ('L23E', 'L4E', 'L5E', 'L6E')  # corresponds to the observables on which the model is trained


n1 = 10   # Number of nodes in the subnetwork

# Per-node model parameters are given by name (not positionally).
# Scalars broadcast over nodes; arrays must have shape (n1,).
subnet1 = Subnetwork(
    model1,
    name='cortex',
    size=n1,
    parameters={'excitability': np.zeros(n1), 'gain': 1.0},
)

# Bottom-up connectivity
w1a = np.ones((n1, n1))  # Connectivity matrix, indexing w[to, from]
subnet1.add_intra_connections(weights=w1a, source='L23E', target='iL4E')

# Connectivity is often sparse -- for a thresholded connectome, a density of a percent or less.
# A scipy sparse matrix is accepted wherever a dense weights= is, here and in net.connect below,
# with the same w[to, from] indexing:
# w1a = scipy.sparse.csr_matrix(...)
# The stored pattern is the set of connections -- an explicitly stored zero is a connection of
# weight zero, not an absent one, so a weight can be swept up from zero. lengths= may stay dense,
# and is then read only where weights has an entry.

# Or if we have multiple sources:
# subnet1.add_intra_connections(weights=w1a, source=['L23E', 'L4E'], target='iL4E', reduce_ports='mean')
# reduce_ports is 'sum' / 'mean' or a sequence of coefficients over the ports in source=;
# together with source= it is pi_src, and it is required exactly when source= names several
# ports (pi_src is scalar-valued, so there is no 'none' here -- monitors below do have one).
# Reduction is done before pre-synaptic nonlinearities and coupling summation.

# Top-down connectivity
w1b = np.ones((n1, n1))
subnet1.add_intra_connections(weights=w1b, source='L5E', target='iL3E')

# Coupling defaults to coupling.Direct(), i.e. I_i = sum_j w_ij * y_j(t - tau_ij); v1 also ships
# Difference (a - b), Kuramoto (sin(a - b)) and Sigmoidal. Couplings whose h_pre uses the second
# argument declare needs_target, and the connection then names the target-side port to combine
# with:
# subnet1.add_intra_connections(weights=w1b, source='L5E', target='iL3E',
#                               coupling=coupling.Difference(), ref_port='L5E')

# Or with time delays:
# d1b = np.ones((n1, n1))   # lengths in mm
# subnet1.add_intra_connections(weights=w1b, source='L5E', target='iL3E', lengths=d1b, velocity=u_prop)

# Delays are simulation parameters, not compiled-in constants, so a velocity sweep costs one
# compilation. What is fixed at configure time is the history buffer, sized from the delays
# present then; to sweep towards *longer* delays, declare the bound up front:
# subnet1.add_intra_connections(..., lengths=d1b, velocity=u_prop, min_velocity=1.0)

# Post-synaptic transformation is shared for all couplings targeting the same input port.
subnet1.set_post('iL4E', 'tanh')         # string for standard operations, or a function. Default: Identity

# Input noise: added to the input port, outside the post-synaptic transformation.
# Discrete-time models only. sigma is a per-step amplitude in the units of the port; a scalar
# broadcasts over nodes, an (n1,) array gives it per node.
subnet1.set_input_noise('iL4E', sigma=0.001)   # Default: none

# State noise (set_state_noise) is available here too. This model's state is latent, so no
# input port is a handle on it; the same call then names a state variable instead:
# subnet1.set_state_noise('z0', sigma=0.01)

# Monitors for the subnetwork.
# Port names are resolved against subnet1's model here, so typos raise immediately.
# reduce_ports acts across ports, not across nodes.
# dt is the emit interval; window is the length of the interval averaged into each sample and
# defaults to dt; align places that window relative to the emit time. Both are multiples of the
# subnetwork dt. A monitor is a recording, so it may look ahead -- align='center' averages
# symmetrically about the emit time, which a coupling could never do.
subnet1.set_monitors(
    monitors.TemporalAverage(['L23E', 'L4E'], dt=100.0, reduce_ports='none'),
    monitors.Bold(['L23E', 'L4E', 'L5E'], reduce_ports='mean', dt=2000.0),   # TR = 2 s
    monitors.TemporalAverage(['L23E', 'L4E', 'L5E'], reduce_ports=[1., 1., 0.5],
                             dt=100.0, window=200.0, align='center')
    # emits every 100 ms the mean over the 200 ms centred on the emit time; windows overlap.
    # align defaults to 'causal' (window ending at the emit time); a lookahead in ms also works.
)
# Monitors are an ordered list, addressed by index; they do not have names.
# >>> subnet1.n_monitors
# 3
# >>> subnet1.monitors[0].n_channels
# 2


# Definition of the second subnetwork (thalamic regions)  ======================================
model2 = WilsonCowan()

# >>> model2.input_ports
# ('e', 'i')   # State variables of the ODE model
# >>> model2.output_ports
# ('e', 'i')   # Same as the inputs: state variables of the ODE model

n2 = 2  # Number of nodes in the second subnetwork

# Subnetwork can be either created from a discrete-time model (dt comes from the model),
# or from a continuous-time model with integration method and dt specified.
# Only fixed-step methods: euler, heun, rk4, euler_maruyama, heun_stochastic.
# Noise below forces a stochastic method.
subnet2 = Subnetwork(model2, name='thalamus', size=n2, parameters={...},
                     method='heun_stochastic', dt=0.5)

# subnet1 (dt = 20.0 ms) and subnet2 (dt = 0.5 ms) now have different time steps,
# necessitating hybrid stepping methods. Every dt must be an integer multiple of the
# smallest one in the network -- here 20.0 / 0.5 = 40.

# Internal connections
w2a = np.ones((n2, n2))
subnet2.add_intra_connections(weights=w2a, source='e', target='e')

# State noise. sigma is a diffusion coefficient ([state] * ms^-1/2), so the noise accumulated
# over a fixed interval of simulated time does not change when dt changes.
# Naming a port here is only a handle on the state variable it feeds additively -- this is not
# input noise, and the post-synaptic transformation does not apply to it. Only ports that enter
# their state equation additively can be named this way.
# Input noise (set_input_noise) is not available for continuous-time models.
subnet2.set_state_noise('e', sigma=0.1)

subnet2.set_monitors(
    monitors.TemporalAverage('e', dt=100.0)    # e state variable
)

# Network and inter-subnetwork connections ============================================
net = Network([subnet1, subnet2]) # Network is composed of one or more subnetworks

# inter connections need to have the right shape
# indexing: w_(to,from)
w21 = np.ones((n2, n1))
w12 = np.ones((n1, n2))

# Communication between subnetworks needs to be handled carefully.
# The bridge resamples the source observables (output ports), not the source states.
# Only observables are kept as history.
net.connect(source=(subnet1, 'L23E'), target=(subnet2, 'e'), weights=w21,
            bridge='linear')   # slow -> fast: linear interpolation

net.connect(source=(subnet2, 'e'), target=(subnet1, 'iL4E'), weights=w12,
            bridge='mean')     # fast -> slow: temporal averaging over the window T_w,
                               # which defaults to the target's dt (with appropriate time delays).
                               # Pass window=... to set T_w explicitly.

# Bridges: 'floor', 'ceil', 'nearest' (round to a grid point), 'linear', 'mean'.
# bridge= must be given whenever source and target have different dt -- that is where the
# interpretation is a modeling choice, so it is never made silently. At equal dt it defaults
# to 'floor', which is a no-op for delays that land on the grid, and otherwise never reaches
# for a sample ahead of t - tau.
#
# 'ceil' and 'nearest' are the exception to the paragraph above: their delays are fixed at
# configure time (that is what makes them checkable for causality), so changing them recompiles.
#
# add_intra_connections above is in fact only syntactic sugar for .connect.
# Since a subnetwork has one dt, these two are equivalent:
#     subnet.add_intra_connections(weights=weights, source=src, target=tgt)
#     net.connect(source=(subnet, src), target=(subnet, tgt), weights=weights)


net.configure() # Compile step: validate, resolve names, build the multi-rate schedule and
                # size buffers. Delays themselves stay dynamic -- only the buffer horizon
                # they need is fixed here. Optional: simulate() calls it.
                #
                # The run length is static (a scan length always is), so simulate() completes
                # the plan with its own T and warmup and caches it on them. Passing them here,
                #     net.configure(T=10000., warmup=1000.)
                # only moves that work -- and any error it raises -- earlier.

# ======================================================================
# Initial conditions.
# Given per subnetwork by name: an (n_nodes, n_state) array, a dict
# {state_var: scalar or (n_nodes,)}, or 'zeros'. The delay history is a history of observables,
# and is filled by assuming the system sat at this state forever; a warm-up run lets the
# resulting transient decay. For ANN models with a latent state, warm-up is the practical way
# to reach a consistent state.
init = {'cortex':   np.zeros((n1, model1.n_state)),
        'thalamus': np.zeros((n2, model2.n_state))}

# Simulate
#   Logic of the simulation:
#     - Check if network is configured
#     - Base tick = the smallest dt; build the superstep schedule
#     - Turn the delay parameters into gather offsets, once, ahead of the loop
#     - Proceed by the base tick
#       - For each subnetwork firing on this tick, all reading the same
#         previous state so the result does not depend on subnetwork order:
#         - Calculate intra connections (with time delays)
#         - Calculate inter connections (with time delays and rate bridging)
#         - Input noise (discrete-time models only) is added to the input ports
#         - Make one step; state noise is consumed inside the stepper, since its scaling
#           is part of the integration scheme (Euler-Maruyama and friends)
#         - Push the new observables into the history buffer (states are not buffered)
#         - Monitors run online to save memory

res = net.simulate(init=init, T=10000., warmup=1000.)   # ms
# init= and state= are alternatives; exactly one is given.

# Warm-up runs the same loop before t = 0 and keeps none of its output. Monitors are not
# switched off, though -- their state carries into the run, so a stateful monitor (BOLD)
# reaches t = 0 already past its own transient.
# A monitor that looks ahead (align='center') is not the symmetric case: the loop never runs
# past T. No stage of a monitor is acausal -- a window is emitted on the step that completes it
# and merely *labelled* earlier -- so align only moves the labels. The sample count is still
# T / dt; what moves is Series.time, which spans (-T_ahead, T - T_ahead]. Labels may be negative
# and, T_ahead being a multiple of the subnetwork dt rather than of the monitor dt, need not sit
# on the monitor's own grid. Labels reaching T are had by asking for T + T_ahead.

# Results: subnetwork by name (or index), monitor by index.
# >>> res['cortex'][0].data.shape
# (100, 10, 2)       # (T / 100 ms, n_nodes, n_channels)
# >>> res['cortex'][1].time.shape
# (5,)               # BOLD at TR = 2 s

# res.final_state can be fed back in to continue the run, or to reuse one warm-up
# across a parameter sweep. Same T as above, so the cached plan and its compilation are reused.
# res2 = net.simulate(state=res.final_state, T=10000.)
