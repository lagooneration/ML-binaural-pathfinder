"""
🎧 Binaural Audio Path Optimization Simulator
============================================

Welcome to the comprehensive binaural audio path optimization system!
This simulator uses machine learning to find optimal navigation paths
in 3D environments with multiple audio sources.

Choose your experience:
"""

import sys
import os
import subprocess

def print_banner():
    """Print the welcome banner."""
    print("=" * 70)
    print("🎧 BINAURAL AUDIO PATH OPTIMIZATION SIMULATOR")
    print("=" * 70)
    print("Find optimal paths through complex audio environments using")
    print("genetic algorithms and binaural masking level differences.")
    print("=" * 70)

def print_menu():
    """Print the main menu."""
    print("\\nChoose your experience:")
    print("\\n1. 🖥️  FULL GUI INTERFACE")
    print("   Complete interactive interface with real-time visualization")
    print("   • Configure audio sources and environment")
    print("   • Watch evolution cycles in real-time") 
    print("   • Interactive parameter tuning")
    print("   • Export results and configurations")
    
    print("\\n2. 🚀 QUICK DEMONSTRATION")
    print("   Fast demonstration showing the optimization process")
    print("   • Pre-configured scenario with two audio sources")
    print("   • Evolution visualization with 25 generations")
    print("   • Comprehensive results analysis")
    print("   • Automatic plot generation")
    
    print("\\n3. 📚 DETAILED EXAMPLES")
    print("   Run multiple example scenarios")
    print("   • Basic path optimization")
    print("   • Parameter sensitivity studies")
    print("   • Binaural masking analysis")
    print("   • Performance comparisons")
    
    print("\\n4. 🧪 SYSTEM TEST")
    print("   Verify all components are working correctly")
    print("   • Test imports and basic functionality")
    print("   • Run mini optimization")
    print("   • Validate binaural calculations")
    
    print("\\n5. ❓ HELP & DOCUMENTATION")
    print("   Show detailed help and documentation")
    
    print("\\n6. 🚪 EXIT")
    print("\\n" + "=" * 70)

def run_script(script_name, description):
    """Run a script with error handling."""
    print(f"\\n🚀 {description}")
    print("-" * 50)
    
    try:
        # Use the configured Python path
        python_cmd = "python"
        result = subprocess.run([python_cmd, script_name], 
                              cwd=os.path.dirname(__file__),
                              capture_output=False)
        
        if result.returncode == 0:
            print(f"\\n✅ {description} completed successfully!")
        else:
            print(f"\\n⚠️  {description} exited with code {result.returncode}")
            
    except FileNotFoundError:
        print(f"\\n❌ Error: Could not find {script_name}")
        print("Make sure all files are in the correct location.")
    except KeyboardInterrupt:
        print(f"\\n⏹️  {description} interrupted by user.")
    except Exception as e:
        print(f"\\n❌ Error running {description}: {e}")

def show_help():
    """Show detailed help information."""
    help_text = '''
📖 BINAURAL AUDIO PATH OPTIMIZATION - DETAILED HELP
==================================================

OVERVIEW:
This system simulates how humans navigate through environments with multiple 
audio sources, using machine learning to find optimal paths that maximize 
the ability to hear specific sounds while considering binaural masking effects.

KEY CONCEPTS:

🎧 Binaural Hearing:
   • Humans use both ears to localize sounds and separate sources
   • Interaural Time Difference (ITD): timing differences between ears
   • Interaural Level Difference (ILD): intensity differences due to head shadow
   • Binaural Masking Level Difference (BMLD): improved detection with both ears

🧬 Genetic Algorithm:
   • Population of potential paths evolves over generations
   • Crossover and mutation create new path variations  
   • Selection pressure favors paths with better audio quality
   • Real-time visualization shows evolution progress

🎯 Optimization Objectives:
   • Maximize signal-to-noise ratio for target audio source
   • Maximize binaural masking benefits
   • Minimize path length for efficiency
   • Balance competing objectives through fitness function

GETTING STARTED:

1. Quick Demo (Option 2):
   • Best for first-time users
   • Shows complete optimization cycle in ~30 seconds
   • Generates comprehensive visualization plots
   • No configuration needed

2. Full GUI (Option 1):
   • Complete control over all parameters
   • Real-time monitoring of optimization
   • Save/load configurations
   • Interactive audio source placement

3. Examples (Option 3):
   • Multiple pre-configured scenarios
   • Parameter studies and comparisons
   • Advanced analysis and plotting

CUSTOMIZATION:

Audio Sources:
   • Position: 3D coordinates in the environment
   • Frequency: Frequency of the audio signal (Hz)
   • Amplitude: Relative intensity of the source

Path Parameters:
   • Start/End: Beginning and ending positions
   • Target Source: Which source to optimize for hearing
   • Waypoints: Number of intermediate path points

Optimization Settings:
   • Population Size: Number of paths in each generation
   • Generations: Maximum evolution cycles
   • Mutation Rate: Probability of random changes
   • Crossover Rate: Probability of combining paths

INTERPRETING RESULTS:

Fitness Score:
   • Higher values indicate better paths
   • Combines SNR, BMLD, and efficiency metrics
   • Typical range: 10-30 for most scenarios

Audio Quality:
   • SNR (Signal-to-Noise Ratio): Target signal vs. interference
   • BMLD: Binaural advantage (0-15 dB typical)
   • Higher values mean clearer audio perception

Path Efficiency:
   • Distance: Total path length in meters
   • Efficiency: Direct distance / actual path length
   • Values close to 1.0 indicate straight-line paths

TROUBLESHOOTING:

Common Issues:
   • Import errors: Run system test (Option 4) first
   • Slow performance: Reduce population size or generations
   • No visualization: Check matplotlib installation
   • Memory issues: Close other applications

Performance Tips:
   • Start with small populations (20-30)
   • Use fewer waypoints (4-6) for faster optimization
   • Monitor convergence to stop early if needed
   • Save good configurations for reuse

SCIENTIFIC BACKGROUND:

This simulator is based on:
   • Psychoacoustic research on binaural hearing
   • Computational models of spatial audio perception
   • Evolutionary optimization algorithms
   • Real-world navigation and path planning

Applications:
   • Hearing aid and cochlear implant research
   • Architectural acoustics design
   • Virtual reality audio systems
   • Assistive navigation technology

For more information, see README.md or the source code documentation.
'''
    
    print(help_text)
    input("\\nPress Enter to return to main menu...")

def main():
    """Main launcher interface."""
    print_banner()
    
    while True:
        print_menu()
        
        try:
            choice = input("Enter your choice (1-6): ").strip()
            
            if choice == '1':
                run_script('main.py', 'Starting Full GUI Interface')
                
            elif choice == '2':
                run_script('demo.py', 'Running Quick Demonstration')
                
            elif choice == '3':
                run_script('examples.py', 'Running Detailed Examples')
                
            elif choice == '4':
                run_script('test_system.py', 'Running System Test')
                
            elif choice == '5':
                show_help()
                
            elif choice == '6':
                print("\\n👋 Thank you for using the Binaural Audio Path Optimizer!")
                print("Happy path finding! 🎧🧬")
                break
                
            else:
                print("\\n❌ Invalid choice. Please enter a number from 1-6.")
                
        except KeyboardInterrupt:
            print("\\n\\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\\n❌ An error occurred: {e}")
            
        input("\\nPress Enter to continue...")

if __name__ == "__main__":
    main()
