
import brian2 as b2
import matplotlib.pyplot as plt

# AdEx model parameters for a typical SST neuron
C = 200 * b2.pF  # Membrane capacitance
gL = 10 * b2.nS  # Leak conductance
EL = -70 * b2.mV  # Resting potential
VT = -50 * b2.mV  # Spike threshold
DeltaT = 2 * b2.mV  # Slope factor
tauw = 300 * b2.ms  # Adaptation time constant
a = 2 * b2.nS  # Subthreshold adaptation
b = 80 * b2.pA  # Spike-triggered adaptation

# AdEx model equations
eqs = """
dv/dt = (gL * (EL - v) + gL * DeltaT * exp((v - VT) / DeltaT) - w + I) / C : volt (unless refractory)
dw/dt = (a * (v - EL) - w) / tauw : amp
I : amp
"""

# Create a neuron
neuron = b2.NeuronGroup(1, eqs,
                    threshold='v > VT',
                    reset='v = EL; w += b',
                    refractory=5 * b2.ms,
                    method='exponential_euler')

# Set initial values
neuron.v = EL
neuron.w = 0

# Monitor the state variables
statemon = b2.StateMonitor(neuron, ['v', 'w'], record=True)
spikemon = b2.SpikeMonitor(neuron)

# Run simulation with no input current
b2.run(100 * b2.ms)

# Apply a step current
neuron.I = 350 * b2.pA
b2.run(400 * b2.ms)

# Turn off the current
neuron.I = 0 * b2.pA
b2.run(100 * b2.ms)

# Plot the results
plt.figure(figsize=(12, 8))

# Plot voltage
plt.subplot(2, 1, 1)
plt.plot(statemon.t / b2.ms, statemon.v[0] / b2.mV, label='v')
plt.xlabel('Time (ms)')
plt.ylabel('Membrane potential (mV)')
plt.title('SST Neuron Simulation (AdEx Model)')
plt.grid(True)

# Plot adaptation current
plt.subplot(2, 1, 2)
plt.plot(statemon.t / b2.ms, statemon.w[0] / b2.pA, label='w', color='orange')
plt.xlabel('Time (ms)')
plt.ylabel('Adaptation current (pA)')
plt.grid(True)

plt.tight_layout()
plt.show()
