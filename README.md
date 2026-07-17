# Binaural Audio Path Optimization Simulator

This project explores how machine learning can assist people with hearing difficulties in navigating complex 3D environments filled with multiple speakers. By modeling binaural hearing effects—such as interaural time and level differences—and accounting for masking phenomena, the system evolves optimal paths that enhance intelligibility of target voices in spatially arranged multi-speaker scenarios. The goal is to provide adaptive navigation strategies that improve access to clear auditory information in challenging acoustic settings.

## Overview

The simulation creates a 3D environment where a person needs to navigate from point A to point B while optimizing their ability to hear specific audio sources. The system uses genetic algorithms to evolve optimal paths that maximize audio quality through binaural masking level difference (BMLD) calculations.

## Demo

Here is a demo of the binaural audio path optimization simulator:

![Binaural Optimization Demo](path_viz.png)

## Key Features

### 🎧 Advanced Audio Modeling
- **Binaural Processing**: Accurate modeling of human binaural hearing
- **Interaural Time Difference (ITD)**: Calculates timing differences between ears
- **Interaural Level Difference (ILD)**: Models intensity differences due to head shadow
- **Binaural Masking Level Difference (BMLD)**: Sophisticated masking calculations
- **3D Spatial Audio**: Full 3D positioning with distance attenuation

### 🧬 Machine Learning Optimization
- **Genetic Algorithm**: Evolutionary path optimization
- **Real-time Visualization**: Live monitoring of evolution cycles
- **Adaptive Parameters**: Configurable mutation and crossover rates
- **Multi-objective Fitness**: Balances audio quality vs. path efficiency
- **Population Diversity**: Maintains genetic diversity for better exploration

### 📊 Interactive Interface
- **Real-time Monitoring**: Live visualization of optimization progress
- **Parameter Tuning**: Interactive controls for all simulation parameters
- **3D Visualization**: Multiple viewpoints (3D, top-down, cross-sections)
- **Audio Quality Graphs**: Real-time plots of SNR and BMLD along paths
- **Export Functionality**: Save configurations and results

## Installation

1. **Clone or download the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### 1. Run the Main GUI Application
```bash
python main.py
```

This launches the full interactive interface where you can:
- Configure audio sources (position, frequency, amplitude)
- Set start/end positions for path optimization
- Adjust genetic algorithm parameters
- Watch real-time optimization progress
- Export results and configurations

### 2. Run Examples
```bash
python examples.py
```

This runs several example scenarios demonstrating different aspects of the system.

## System Architecture

### Core Components

1. **SimulationEngine** (`src/simulation_engine.py`)
   - Coordinates all simulation components
   - Manages 3D environment and audio sources
   - Handles binaural audio processing

2. **GeneticAlgorithmOptimizer** (`src/genetic_optimizer.py`)
   - Implements evolutionary path optimization
   - Manages population evolution and selection
   - Provides real-time callbacks for visualization

3. **RealTimeVisualizer** (`src/visualization.py`)
   - Real-time matplotlib-based visualization
   - Multiple synchronized plots
   - Thread-safe updates during optimization

4. **MainInterface** (`src/ui/main_interface.py`)
   - Complete Tkinter-based GUI
   - Parameter editing widgets
   - Embedded matplotlib visualization

## Scientific Background

### Binaural Masking Level Difference (BMLD)

BMLD represents the improvement in signal detection when using both ears compared to one ear. It's calculated based on:

```
BMLD = f(interaural_phase_difference, frequency, signal_masker_relationship)
```

The system models this as:
- **In-phase signals**: Minimal BMLD benefit
- **Out-of-phase signals**: Maximum BMLD benefit (up to 15 dB)
- **Frequency dependency**: Higher frequencies show reduced BMLD

### Path Optimization Fitness Function

The genetic algorithm optimizes paths using a multi-component fitness function:

```
Fitness = α × SNR_mean + β × BMLD_mean - γ × Distance_penalty
```

Where:
- **SNR_mean**: Average signal-to-noise ratio along the path
- **BMLD_mean**: Average binaural masking benefit
- **Distance_penalty**: Efficiency penalty for longer paths

### Genetic Algorithm Details

- **Chromosome Representation**: Each path is encoded as waypoints with position and head orientation
- **Crossover**: Single-point crossover preserving start/end points
- **Mutation**: Gaussian noise applied to waypoint positions and orientations
- **Selection**: Tournament selection with elitism
- **Population Management**: Maintains diversity through adaptive parameters

## Configuration

### Audio Sources

Each audio source has the following parameters:

```python
{
    "name": "Source Name",
    "position": [x, y, z],  # 3D coordinates in meters
    "frequency": 440,       # Frequency in Hz
    "amplitude": 1.0        # Amplitude multiplier
}
```

### Path Configuration

```python
{
    "start_pos": [1, 1, 1.5],    # Starting position [x, y, z]
    "end_pos": [9, 9, 1.5],      # Ending position [x, y, z]
    "target_source": 0           # Index of target source to optimize for
}
```

### Optimization Parameters

```python
{
    "population_size": 50,        # Number of individuals in population
    "max_generations": 100,       # Maximum evolution cycles
    "mutation_rate": 0.1,         # Probability of mutation
    "crossover_rate": 0.8,        # Probability of crossover
    "num_waypoints": 8            # Number of intermediate waypoints
}
```

## Usage Examples

### Basic Optimization

```python
from src.simulation_engine import SimulationEngine
from src.genetic_optimizer import GeneticAlgorithmOptimizer
import numpy as np

# Setup simulation
sim = SimulationEngine()

# Define fitness function
def fitness_function(chromosome):
    path = chromosome.get_path_points()
    orientations = chromosome.get_head_orientations()
    return sim.path_evaluator.evaluate_path(path, 0, orientations)

# Run optimization
optimizer = GeneticAlgorithmOptimizer()
results = optimizer.optimize(
    fitness_function=fitness_function,
    start_pos=np.array([1, 1, 1.5]),
    end_pos=np.array([9, 9, 1.5])
)
```

### Custom Audio Configuration

```python
from src.simulation_engine import AudioSource

# Create custom sources
piano = AudioSource(position=(2, 2, 1.5), frequency=440, amplitude=1.0, name="Piano")
violin = AudioSource(position=(8, 8, 1.5), frequency=880, amplitude=0.8, name="Violin")

# Add to simulation
sim.environment.sources = [piano, violin]
```

### Real-time Visualization

```python
from src.visualization import RealTimeVisualizer

# Setup visualizer
visualizer = RealTimeVisualizer()
visualizer.setup_plots()

# Set callbacks for live updates
def generation_callback(stats, population):
    visualizer.update_generation(stats, population)

def path_callback(chromosome):
    visualizer.update_best_path(chromosome)

optimizer.set_callbacks(generation_callback, path_callback)
visualizer.start_animation()
```

## Output and Results

The system provides several types of output:

### 1. Optimization Metrics
- **Best Fitness**: Highest achieved fitness score
- **Convergence Data**: Fitness evolution over generations
- **Population Statistics**: Mean, standard deviation, diversity metrics

### 2. Path Analysis
- **Audio Quality Profile**: SNR values along the optimal path
- **BMLD Profile**: Binaural masking benefits at each position
- **Distance Efficiency**: Total path length and efficiency metrics

### 3. Visualization Outputs
- **3D Path Visualization**: Complete 3D view with sources and optimal path
- **Top-down View**: 2D projection with head orientations
- **Fitness Evolution**: Real-time convergence plots
- **Audio Quality Graphs**: SNR and BMLD along the path

### 4. Export Formats
- **PNG Images**: High-resolution visualization exports
- **CSV Data**: Detailed numerical results and paths
- **JSON Configs**: Complete simulation configurations

## Advanced Features

### Custom Fitness Functions

You can define custom fitness functions for specific scenarios:

```python
def custom_fitness(chromosome):
    path = chromosome.get_path_points()
    
    # Add custom constraints
    obstacle_penalty = calculate_obstacle_avoidance(path)
    energy_cost = calculate_movement_energy(path)
    
    base_evaluation = sim.path_evaluator.evaluate_path(path, target_source)
    
    return base_evaluation['fitness'] - obstacle_penalty - energy_cost
```

### Parameter Studies

The system supports systematic parameter studies:

```python
# Test different source configurations
configs = [
    {"freq1": 440, "freq2": 880},
    {"freq1": 440, "freq2": 500},
    {"freq1": 200, "freq2": 2000}
]

results = {}
for config in configs:
    # Setup and run optimization
    result = run_optimization(config)
    results[config] = result
```

## Performance Considerations

### Computational Complexity
- **Population Size**: Linear impact on computation time
- **Generation Count**: Linear impact on total time
- **Waypoint Count**: Exponential impact on search space
- **Environment Size**: Minimal impact (efficient spatial calculations)

### Memory Usage
- **Population Storage**: ~1MB per 100 individuals with 10 waypoints
- **Visualization**: ~50MB for real-time plotting
- **Audio Processing**: Minimal (analytical calculations)

### Optimization Tips
1. **Start Small**: Begin with small populations and few generations
2. **Tune Gradually**: Adjust mutation rates based on convergence behavior
3. **Use Callbacks**: Monitor progress to detect premature convergence
4. **Save Regularly**: Export good configurations for later use

## Troubleshooting

### Common Issues

1. **Installation Problems**
   - Ensure Python 3.8+ is installed
   - Use virtual environment to avoid conflicts
   - Install PyAudio separately if needed: `pip install PyAudio`

2. **Visualization Issues**
   - Update matplotlib: `pip install matplotlib --upgrade`
   - Check Tkinter installation: `python -m tkinter`

3. **Performance Problems**
   - Reduce population size for faster iterations
   - Decrease number of waypoints
   - Use background optimization for large problems

4. **Memory Issues**
   - Close visualization windows when not needed
   - Reduce maximum generations
   - Clear population history periodically

## Extensions and Modifications

The system is designed for extensibility:

### Adding New Audio Models
```python
class CustomAudioSource(AudioSource):
    def get_intensity_at_position(self, listener_pos):
        # Custom intensity calculation
        return custom_calculation(listener_pos)
```

### Custom Optimization Algorithms
```python
class CustomOptimizer:
    def optimize(self, fitness_function, **kwargs):
        # Implement custom optimization algorithm
        pass
```

### Enhanced Visualization
```python
class CustomVisualizer(RealTimeVisualizer):
    def setup_custom_plots(self):
        # Add new visualization components
        pass
```

## Research Applications

This system can be used for:

1. **Auditory Perception Research**: Study spatial hearing in complex environments
2. **Assistive Technology**: Design navigation aids for hearing-impaired individuals
3. **Architecture**: Optimize acoustic environments in buildings
4. **Virtual Reality**: Create realistic spatial audio experiences
5. **Game Development**: Implement intelligent NPCs with spatial audio awareness

## License

This project is provided for educational and research purposes. Please cite appropriately if used in academic work.

## Contributing

Contributions are welcome! Areas for improvement:
- Additional audio models (reverb, doppler effects)
- Alternative optimization algorithms (reinforcement learning)
- 3D obstacle avoidance
- Real-time audio input/output
- GPU acceleration for large populations

## Demo Output
🎹 Source 1 (Piano): 440Hz at [2. 3.]
🎻 Source 2 (Violin): 880Hz at [7. 6.]
📍 Start: [1. 1.], End: [9. 9.]
🎯 Target: Piano
\n🧬 Starting genetic algorithm optimization...
Watching evolution cycles...
Generation  0: Best= 15.34, Mean=  8.32, Improvement=+15.34
Generation  1: Best= 17.58, Mean= 12.26, Improvement=+17.58
Generation  2: Best= 18.72, Mean= 15.24, Improvement=+18.72
Generation  3: Best= 19.33, Mean= 16.41, Improvement=+19.33
Generation  4: Best= 19.33, Mean= 17.25, Improvement=+19.33
Generation  5: Best= 19.33, Mean= 17.43, Improvement=+19.33
Generation  6: Best= 20.67, Mean= 18.34, Improvement=+20.67
Generation  7: Best= 20.67, Mean= 18.53, Improvement=+20.67
Generation  8: Best= 20.67, Mean= 18.76, Improvement=+20.67
Generation  9: Best= 21.00, Mean= 19.35, Improvement=+21.00
Generation 10: Best= 21.79, Mean= 19.39, Improvement=+21.79
Generation 11: Best= 22.15, Mean= 19.97, Improvement=+22.15
Generation 12: Best= 22.15, Mean= 21.03, Improvement=+22.15
Generation 13: Best= 22.94, Mean= 20.88, Improvement=+22.94
Generation 14: Best= 23.16, Mean= 21.31, Improvement=+23.16
Generation 15: Best= 24.19, Mean= 21.99, Improvement=+24.19
Generation 16: Best= 25.16, Mean= 22.33, Improvement=+25.16
Generation 17: Best= 25.16, Mean= 22.81, Improvement=+25.16
Generation 18: Best= 25.64, Mean= 23.09, Improvement=+25.64
Generation 19: Best= 25.64, Mean= 22.84, Improvement=+25.64
Generation 20: Best= 25.92, Mean= 23.46, Improvement=+25.92
Generation 21: Best= 26.75, Mean= 23.79, Improvement=+26.75
Generation 22: Best= 26.98, Mean= 24.58, Improvement=+26.98
Generation 23: Best= 27.04, Mean= 25.15, Improvement=+27.04
Generation 24: Best= 27.04, Mean= 25.56, Improvement=+27.04
\n✅ Optimization completed in 0.3 seconds!
🏆 Best fitness achieved: 27.035
📈 Total generations: 24
\n📊 Best Path Analysis:
   Mean SNR: 17.52 dB
   Mean BMLD: 10.68 dB
   Path length: 11.65 m
   Efficiency: 0.97

## Contact

For questions, suggestions, or collaborations, please open an issue in the project repository.

---

*This simulation represents a simplified model of binaural hearing and should not be considered medically accurate for clinical applications.*
