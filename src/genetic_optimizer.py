"""
Genetic Algorithm for Path Optimization
"""

import numpy as np
import random
from typing import List, Tuple, Dict, Optional, Callable
from dataclasses import dataclass
import copy

@dataclass
class PathGene:
    """Represents a gene in the genetic algorithm (a path point)."""
    position: np.ndarray
    head_orientation: float = 0.0
    
    def mutate(self, bounds: Tuple[float, float, float], mutation_rate: float = 0.1):
        """Mutate the gene."""
        if random.random() < mutation_rate:
            # Mutate position
            noise = np.random.normal(0, 0.5, 3)
            new_pos = self.position + noise
            # Clamp to bounds
            new_pos[0] = np.clip(new_pos[0], 0, bounds[0])
            new_pos[1] = np.clip(new_pos[1], 0, bounds[1])
            new_pos[2] = np.clip(new_pos[2], 0, bounds[2])
            self.position = new_pos
        
        if random.random() < mutation_rate:
            # Mutate head orientation
            self.head_orientation += np.random.normal(0, 0.3)
            self.head_orientation = self.head_orientation % (2 * np.pi)

class PathChromosome:
    """Represents a complete path as a chromosome."""
    
    def __init__(self, start_pos: np.ndarray, end_pos: np.ndarray, 
                 num_waypoints: int = 8, bounds: Tuple[float, float, float] = (10, 10, 3)):
        self.start_pos = start_pos
        self.end_pos = end_pos
        self.bounds = bounds
        self.genes: List[PathGene] = []
        self.fitness = 0.0
        self.evaluation_data = {}
        
        # Initialize random path
        self._initialize_random_path(num_waypoints)
    
    def _initialize_random_path(self, num_waypoints: int):
        """Initialize a random path between start and end positions."""
        self.genes = []
        
        # Add start position
        self.genes.append(PathGene(self.start_pos.copy(), 0.0))
        
        # Add random waypoints
        for i in range(num_waypoints):
            # Interpolate between start and end, add some randomness
            alpha = (i + 1) / (num_waypoints + 1)
            base_pos = self.start_pos * (1 - alpha) + self.end_pos * alpha
            
            # Add random deviation
            noise = np.random.normal(0, 1.0, 3)
            random_pos = base_pos + noise
            
            # Clamp to bounds
            random_pos[0] = np.clip(random_pos[0], 0, self.bounds[0])
            random_pos[1] = np.clip(random_pos[1], 0, self.bounds[1])
            random_pos[2] = np.clip(random_pos[2], 0, self.bounds[2])
            
            random_orientation = random.uniform(0, 2 * np.pi)
            self.genes.append(PathGene(random_pos, random_orientation))
        
        # Add end position
        self.genes.append(PathGene(self.end_pos.copy(), 0.0))
    
    def get_path_points(self) -> List[np.ndarray]:
        """Get path as list of positions."""
        return [gene.position for gene in self.genes]
    
    def get_head_orientations(self) -> List[float]:
        """Get head orientations along the path."""
        return [gene.head_orientation for gene in self.genes]
    
    def mutate(self, mutation_rate: float = 0.1):
        """Mutate the chromosome."""
        # Don't mutate start and end points
        for i in range(1, len(self.genes) - 1):
            self.genes[i].mutate(self.bounds, mutation_rate)
    
    def crossover(self, other: 'PathChromosome') -> 'PathChromosome':
        """Create offspring through crossover with another chromosome."""
        if len(self.genes) != len(other.genes):
            raise ValueError("Chromosomes must have same length for crossover")
        
        offspring = PathChromosome(self.start_pos, self.end_pos, 0, self.bounds)
        offspring.genes = []
        
        # Single-point crossover
        crossover_point = random.randint(1, len(self.genes) - 2)
        
        for i in range(len(self.genes)):
            if i == 0 or i == len(self.genes) - 1:
                # Keep start and end points
                offspring.genes.append(copy.deepcopy(self.genes[i]))
            elif i < crossover_point:
                offspring.genes.append(copy.deepcopy(self.genes[i]))
            else:
                offspring.genes.append(copy.deepcopy(other.genes[i]))
        
        return offspring
    
    def smooth_path(self):
        """Apply smoothing to make the path more natural."""
        if len(self.genes) < 3:
            return
        
        # Simple moving average smoothing (skip start and end)
        for i in range(1, len(self.genes) - 1):
            if i > 0 and i < len(self.genes) - 1:
                prev_pos = self.genes[i-1].position
                curr_pos = self.genes[i].position
                next_pos = self.genes[i+1].position
                
                # Weighted average
                smoothed_pos = 0.25 * prev_pos + 0.5 * curr_pos + 0.25 * next_pos
                
                # Clamp to bounds
                smoothed_pos[0] = np.clip(smoothed_pos[0], 0, self.bounds[0])
                smoothed_pos[1] = np.clip(smoothed_pos[1], 0, self.bounds[1])
                smoothed_pos[2] = np.clip(smoothed_pos[2], 0, self.bounds[2])
                
                self.genes[i].position = smoothed_pos

class GeneticAlgorithmOptimizer:
    """Genetic Algorithm for optimizing audio paths."""
    
    def __init__(self, 
                 population_size: int = 50,
                 mutation_rate: float = 0.1,
                 crossover_rate: float = 0.8,
                 elite_ratio: float = 0.1,
                 max_generations: int = 100):
        
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_ratio = elite_ratio
        self.max_generations = max_generations
        
        self.population: List[PathChromosome] = []
        self.generation = 0
        self.best_chromosome: Optional[PathChromosome] = None
        self.fitness_history: List[Dict] = []
        
        # Callbacks for real-time updates
        self.generation_callback: Optional[Callable] = None
        self.best_path_callback: Optional[Callable] = None
    
    def initialize_population(self, start_pos: np.ndarray, end_pos: np.ndarray,
                            num_waypoints: int = 8, 
                            bounds: Tuple[float, float, float] = (10, 10, 3)):
        """Initialize the population with random chromosomes."""
        self.population = []
        for _ in range(self.population_size):
            chromosome = PathChromosome(start_pos, end_pos, num_waypoints, bounds)
            self.population.append(chromosome)
        
        self.generation = 0
        self.best_chromosome = None
        self.fitness_history = []
    
    def evaluate_population(self, fitness_function: Callable[[PathChromosome], Dict]):
        """Evaluate fitness for all chromosomes in the population."""
        for chromosome in self.population:
            evaluation = fitness_function(chromosome)
            chromosome.fitness = evaluation['fitness']
            chromosome.evaluation_data = evaluation
        
        # Sort by fitness (descending)
        self.population.sort(key=lambda x: x.fitness, reverse=True)
        
        # Update best chromosome
        if self.best_chromosome is None or self.population[0].fitness > self.best_chromosome.fitness:
            self.best_chromosome = copy.deepcopy(self.population[0])
    
    def selection_tournament(self, tournament_size: int = 3) -> PathChromosome:
        """Tournament selection."""
        tournament = random.sample(self.population, tournament_size)
        return max(tournament, key=lambda x: x.fitness)
    
    def evolve_generation(self):
        """Evolve one generation."""
        new_population = []
        
        # Elite selection
        elite_count = int(self.population_size * self.elite_ratio)
        new_population.extend(copy.deepcopy(self.population[:elite_count]))
        
        # Generate offspring
        while len(new_population) < self.population_size:
            parent1 = self.selection_tournament()
            parent2 = self.selection_tournament()
            
            if random.random() < self.crossover_rate:
                offspring = parent1.crossover(parent2)
            else:
                offspring = copy.deepcopy(parent1)
            
            offspring.mutate(self.mutation_rate)
            offspring.smooth_path()
            
            new_population.append(offspring)
        
        self.population = new_population
        self.generation += 1
    
    def optimize(self, fitness_function: Callable[[PathChromosome], Dict],
                start_pos: np.ndarray, end_pos: np.ndarray,
                num_waypoints: int = 8, 
                bounds: Tuple[float, float, float] = (10, 10, 3)) -> Dict:
        """
        Run the genetic algorithm optimization.
        
        Returns:
            Dictionary with optimization results
        """
        # Initialize population
        self.initialize_population(start_pos, end_pos, num_waypoints, bounds)
        
        # Evolution loop
        for generation in range(self.max_generations):
            # Evaluate population
            self.evaluate_population(fitness_function)
            
            # Record statistics
            fitnesses = [chromosome.fitness for chromosome in self.population]
            generation_stats = {
                'generation': self.generation,
                'best_fitness': max(fitnesses),
                'mean_fitness': np.mean(fitnesses),
                'std_fitness': np.std(fitnesses),
                'worst_fitness': min(fitnesses)
            }
            self.fitness_history.append(generation_stats)
            
            # Callbacks for real-time visualization
            if self.generation_callback:
                self.generation_callback(generation_stats, self.population)
            
            if self.best_path_callback and self.best_chromosome:
                self.best_path_callback(self.best_chromosome)
            
            # Early stopping if converged
            if len(self.fitness_history) > 10:
                recent_improvements = [
                    self.fitness_history[i]['best_fitness'] - self.fitness_history[i-5]['best_fitness']
                    for i in range(len(self.fitness_history)-5, len(self.fitness_history))
                ]
                if max(recent_improvements) < 0.01:  # Very small improvement
                    print(f"Converged at generation {self.generation}")
                    break
            
            # Evolve to next generation
            if generation < self.max_generations - 1:
                self.evolve_generation()
        
        # Final evaluation
        self.evaluate_population(fitness_function)
        
        return {
            'best_chromosome': self.best_chromosome,
            'best_fitness': self.best_chromosome.fitness if self.best_chromosome else 0,
            'generations': self.generation,
            'fitness_history': self.fitness_history,
            'final_population': self.population[:10]  # Top 10 solutions
        }
    
    def set_callbacks(self, generation_callback: Optional[Callable] = None,
                     best_path_callback: Optional[Callable] = None):
        """Set callbacks for real-time updates during optimization."""
        self.generation_callback = generation_callback
        self.best_path_callback = best_path_callback
