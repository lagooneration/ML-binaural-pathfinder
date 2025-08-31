"""
Interactive demonstration of binaural audio path optimization
showing evolution cycles and optimal path finding.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import time

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from simulation_engine import SimulationEngine, AudioSource
from genetic_optimizer import GeneticAlgorithmOptimizer
import matplotlib.patches as patches

def demonstrate_evolution():
    """
    Demonstrate the evolution process with real-time visualization
    showing how the genetic algorithm finds optimal paths.
    """
    print("🎧 Binaural Audio Path Optimization Demonstration")
    print("=" * 60)
    print("Setting up environment with two audio sources...")
    
    # Setup simulation environment
    sim = SimulationEngine()
    
    # Configure two audio sources with different characteristics
    source1 = AudioSource(position=(2, 3, 1.5), frequency=440, amplitude=1.0, name="Piano")
    source2 = AudioSource(position=(7, 6, 1.5), frequency=880, amplitude=1.2, name="Violin")
    
    sim.environment.sources = [source1, source2]
    sim.path_evaluator = sim.path_evaluator.__class__(
        sim.environment, sim.binaural_processor
    )
    
    # Setup path optimization parameters
    start_pos = np.array([1, 1, 1.5])
    end_pos = np.array([9, 9, 1.5])
    target_source = 0  # Optimize to hear Piano clearly
    
    print(f"🎹 Source 1 (Piano): {source1.frequency}Hz at {source1.position[:2]}")
    print(f"🎻 Source 2 (Violin): {source2.frequency}Hz at {source2.position[:2]}")
    print(f"📍 Start: {start_pos[:2]}, End: {end_pos[:2]}")
    print(f"🎯 Target: {sim.environment.sources[target_source].name}")
    
    # Setup genetic algorithm with moderate parameters for demonstration
    optimizer = GeneticAlgorithmOptimizer(
        population_size=30,
        mutation_rate=0.15,
        crossover_rate=0.8,
        max_generations=25
    )
    
    # Storage for evolution data
    evolution_data = {
        'generations': [],
        'best_fitnesses': [],
        'mean_fitnesses': [],
        'best_paths': [],
        'population_snapshots': []
    }
    
    # Define fitness function
    def fitness_function(chromosome):
        path_points = chromosome.get_path_points()
        head_orientations = chromosome.get_head_orientations()
        return sim.path_evaluator.evaluate_path(
            path_points, target_source, head_orientations
        )
    
    # Callback to capture evolution data
    def evolution_callback(stats, population):
        evolution_data['generations'].append(stats['generation'])
        evolution_data['best_fitnesses'].append(stats['best_fitness'])
        evolution_data['mean_fitnesses'].append(stats['mean_fitness'])
        
        # Store best path from this generation
        best_chromosome = max(population, key=lambda x: x.fitness)
        evolution_data['best_paths'].append(best_chromosome.get_path_points())
        
        # Store population snapshot every few generations
        if stats['generation'] % 5 == 0:
            evolution_data['population_snapshots'].append({
                'generation': stats['generation'],
                'population': [chrom.get_path_points() for chrom in population[:10]]
            })
        
        # Print progress
        print(f"Generation {stats['generation']:2d}: "
              f"Best={stats['best_fitness']:6.2f}, "
              f"Mean={stats['mean_fitness']:6.2f}, "
              f"Improvement={stats['best_fitness'] - stats.get('prev_best', 0):+5.2f}")
        stats['prev_best'] = stats['best_fitness']
    
    optimizer.set_callbacks(evolution_callback)
    
    print("\\n🧬 Starting genetic algorithm optimization...")
    print("Watching evolution cycles...")
    
    start_time = time.time()
    
    # Run optimization
    results = optimizer.optimize(
        fitness_function=fitness_function,
        start_pos=start_pos,
        end_pos=end_pos,
        num_waypoints=6,
        bounds=sim.environment.bounds
    )
    
    end_time = time.time()
    
    print(f"\\n✅ Optimization completed in {end_time - start_time:.1f} seconds!")
    print(f"🏆 Best fitness achieved: {results['best_fitness']:.3f}")
    print(f"📈 Total generations: {results['generations']}")
    
    # Analyze the best solution
    if results['best_chromosome']:
        best_path = results['best_chromosome'].get_path_points()
        evaluation = results['best_chromosome'].evaluation_data
        
        print(f"\\n📊 Best Path Analysis:")
        print(f"   Mean SNR: {evaluation['mean_audio_quality']:.2f} dB")
        print(f"   Mean BMLD: {evaluation['mean_bmld']:.2f} dB")
        print(f"   Path length: {evaluation['total_distance']:.2f} m")
        print(f"   Efficiency: {np.linalg.norm(end_pos - start_pos) / evaluation['total_distance']:.2f}")
    
    # Create comprehensive visualization
    create_evolution_visualization(evolution_data, sim, start_pos, end_pos)
    
    return evolution_data, results

def create_evolution_visualization(evolution_data, sim, start_pos, end_pos):
    """Create a comprehensive visualization of the evolution process."""
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Environment overview with final optimal path
    ax1 = plt.subplot(2, 3, 1)
    ax1.set_title('🎧 Optimal Path in Audio Environment')
    
    # Plot environment bounds
    ax1.set_xlim(0, sim.environment.bounds[0])
    ax1.set_ylim(0, sim.environment.bounds[1])
    ax1.grid(True, alpha=0.3)
    
    # Plot audio sources
    for i, source in enumerate(sim.environment.sources):
        pos = source.position
        circle = plt.Circle((pos[0], pos[1]), 0.5, color=f'C{i}', alpha=0.7)
        ax1.add_patch(circle)
        ax1.text(pos[0], pos[1] + 0.7, f'{source.name}\\n{source.frequency}Hz', 
                ha='center', va='bottom', fontsize=9, weight='bold')
    
    # Plot final optimal path
    if evolution_data['best_paths']:
        final_path = evolution_data['best_paths'][-1]
        x_coords = [p[0] for p in final_path]
        y_coords = [p[1] for p in final_path]
        
        ax1.plot(x_coords, y_coords, 'g-', linewidth=4, alpha=0.8, label='Optimal Path')
        ax1.scatter([start_pos[0]], [start_pos[1]], c='green', s=150, marker='o', 
                   label='Start', zorder=10)
        ax1.scatter([end_pos[0]], [end_pos[1]], c='red', s=150, marker='s', 
                   label='End', zorder=10)
    
    ax1.set_xlabel('X Position (m)')
    ax1.set_ylabel('Y Position (m)')
    ax1.legend()
    ax1.set_aspect('equal')
    
    # 2. Evolution of fitness over generations
    ax2 = plt.subplot(2, 3, 2)
    ax2.set_title('🧬 Fitness Evolution')
    
    if evolution_data['generations']:
        ax2.plot(evolution_data['generations'], evolution_data['best_fitnesses'], 
                'r-', linewidth=3, label='Best Fitness', marker='o', markersize=4)
        ax2.plot(evolution_data['generations'], evolution_data['mean_fitnesses'], 
                'b-', linewidth=2, label='Mean Fitness', alpha=0.7)
        
        # Highlight major improvements
        best_fits = evolution_data['best_fitnesses']
        improvements = [i for i in range(1, len(best_fits)) 
                       if best_fits[i] > best_fits[i-1] + 0.5]
        
        if improvements:
            ax2.scatter([evolution_data['generations'][i] for i in improvements],
                       [evolution_data['best_fitnesses'][i] for i in improvements],
                       c='orange', s=60, marker='*', label='Major Improvements', zorder=10)
    
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Fitness Score')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Path evolution over time (showing key generations)
    ax3 = plt.subplot(2, 3, 3)
    ax3.set_title('🔄 Path Evolution Over Generations')
    ax3.set_xlim(0, sim.environment.bounds[0])
    ax3.set_ylim(0, sim.environment.bounds[1])
    
    # Show paths from several key generations
    if len(evolution_data['best_paths']) > 1:
        # Show initial, middle, and final paths
        key_indices = [0, len(evolution_data['best_paths'])//2, -1]
        colors = ['red', 'orange', 'green']
        alphas = [0.4, 0.6, 1.0]
        labels = ['Initial', 'Intermediate', 'Final']
        
        for idx, color, alpha, label in zip(key_indices, colors, alphas, labels):
            if idx < len(evolution_data['best_paths']):
                path = evolution_data['best_paths'][idx]
                x_coords = [p[0] for p in path]
                y_coords = [p[1] for p in path]
                ax3.plot(x_coords, y_coords, color=color, linewidth=3, 
                        alpha=alpha, label=f'{label} (Gen {evolution_data["generations"][idx]})')
    
    # Add sources
    for i, source in enumerate(sim.environment.sources):
        pos = source.position
        ax3.scatter([pos[0]], [pos[1]], c=f'C{i}', s=100, marker='*')
    
    ax3.set_xlabel('X Position (m)')
    ax3.set_ylabel('Y Position (m)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_aspect('equal')
    
    # 4. Population diversity visualization
    ax4 = plt.subplot(2, 3, 4)
    ax4.set_title('👥 Population Diversity')
    
    if evolution_data['population_snapshots']:
        # Show population spread at different generations
        for snapshot in evolution_data['population_snapshots']:
            gen = snapshot['generation']
            population = snapshot['population']
            
            # Calculate path diversity (variance in waypoint positions)
            diversities = []
            for i in range(1, len(population[0]) - 1):  # Skip start and end points
                waypoint_positions = np.array([path[i][:2] for path in population])
                diversity = np.var(waypoint_positions)
                diversities.append(diversity)
            
            avg_diversity = np.mean(diversities) if diversities else 0
            ax4.scatter([gen], [avg_diversity], s=60, alpha=0.7)
    
    ax4.set_xlabel('Generation')
    ax4.set_ylabel('Average Waypoint Variance')
    ax4.grid(True, alpha=0.3)
    
    # 5. Audio quality analysis
    ax5 = plt.subplot(2, 3, 5)
    ax5.set_title('🔊 Audio Quality Along Optimal Path')
    
    # Get the best chromosome for detailed analysis
    if evolution_data['best_paths']:
        # Calculate audio quality for the final path
        final_path = evolution_data['best_paths'][-1]
        
        # Recalculate evaluation for plotting
        head_orientations = [0.0] * len(final_path)  # Simplified
        path_evaluation = sim.path_evaluator.evaluate_path(final_path, 0, head_orientations)
        
        if 'audio_quality_scores' in path_evaluation:
            positions = range(len(path_evaluation['audio_quality_scores']))
            ax5.plot(positions, path_evaluation['audio_quality_scores'], 
                    'b-', linewidth=2, label='SNR (dB)')
            
            if 'bmld_scores' in path_evaluation:
                ax5_twin = ax5.twinx()
                ax5_twin.plot(positions, path_evaluation['bmld_scores'], 
                             'r--', linewidth=2, label='BMLD (dB)')
                ax5_twin.set_ylabel('BMLD (dB)', color='red')
    
    ax5.set_xlabel('Position Along Path')
    ax5.set_ylabel('SNR (dB)', color='blue')
    ax5.grid(True, alpha=0.3)
    
    # 6. Binaural advantage visualization
    ax6 = plt.subplot(2, 3, 6)
    ax6.set_title('👂 Binaural Hearing Advantage')
    
    # Create a simple heatmap showing BMLD across the environment
    x_grid = np.linspace(0, sim.environment.bounds[0], 20)
    y_grid = np.linspace(0, sim.environment.bounds[1], 20)
    bmld_grid = np.zeros((len(y_grid), len(x_grid)))
    
    for i, y in enumerate(y_grid):
        for j, x in enumerate(x_grid):
            listener_pos = np.array([x, y, 1.5])
            bmld = sim.binaural_processor.calculate_bmld(
                sim.environment.sources[0], sim.environment.sources[1], 
                listener_pos, 0.0
            )
            bmld_grid[i, j] = bmld
    
    im = ax6.imshow(bmld_grid, extent=[0, sim.environment.bounds[0], 0, sim.environment.bounds[1]], 
                   origin='lower', cmap='viridis', alpha=0.8)
    plt.colorbar(im, ax=ax6, label='BMLD (dB)')
    
    # Overlay optimal path
    if evolution_data['best_paths']:
        final_path = evolution_data['best_paths'][-1]
        x_coords = [p[0] for p in final_path]
        y_coords = [p[1] for p in final_path]
        ax6.plot(x_coords, y_coords, 'w-', linewidth=3, alpha=0.9)
    
    # Mark sources
    for source in sim.environment.sources:
        pos = source.position
        ax6.scatter([pos[0]], [pos[1]], c='red', s=100, marker='*')
    
    ax6.set_xlabel('X Position (m)')
    ax6.set_ylabel('Y Position (m)')
    
    plt.tight_layout()
    plt.savefig('binaural_optimization_demo.png', dpi=300, bbox_inches='tight')
    print(f"\\n📸 Comprehensive visualization saved as 'binaural_optimization_demo.png'")
    plt.show()

def main():
    """Run the interactive demonstration."""
    print("Welcome to the Binaural Audio Path Optimization Demonstration!")
    print("This will show you how machine learning finds optimal paths")
    print("for navigation in environments with multiple audio sources.\\n")
    
    input("Press Enter to start the demonstration...")
    
    try:
        evolution_data, results = demonstrate_evolution()
        
        print("\\n" + "="*60)
        print("🎉 Demonstration completed successfully!")
        print("\\nKey takeaways:")
        print("• The genetic algorithm evolved paths over multiple generations")
        print("• Binaural hearing provides significant advantages in complex audio environments")
        print("• The optimal path balances audio quality and movement efficiency")
        print("• Real-time visualization helps understand the optimization process")
        
        print("\\n💡 Next steps:")
        print("• Run 'python main.py' for the full interactive GUI")
        print("• Run 'python examples.py' for more detailed examples")
        print("• Modify parameters in the code to explore different scenarios")
        
    except KeyboardInterrupt:
        print("\\n⏹️  Demonstration interrupted by user.")
    except Exception as e:
        print(f"\\n❌ An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
