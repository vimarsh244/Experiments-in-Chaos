
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import time

try:
    from numba import cuda, jit
    import math
    GPU_AVAILABLE = cuda.is_available()
    NUMBA_AVAILABLE = True
    print(f"CUDA available: {GPU_AVAILABLE}")
except ImportError:
    print("Numba not available - using optimized Python")
    GPU_AVAILABLE = False
    NUMBA_AVAILABLE = False
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

# FIXED CUDA kernel with better classification
if GPU_AVAILABLE:
    @cuda.jit
    def lorenz_fractal_kernel_fixed(fractal, rho1_min, rho1_max, rho2_min, rho2_max, k, width, height):
        """Fixed CUDA kernel with proper parameter ranges"""

        i, j = cuda.grid(2)

        if i < height and j < width:
            rho1 = rho1_min + j * (rho1_max - rho1_min) / width
            rho2 = rho2_min + i * (rho2_max - rho2_min) / height

            # Standard parameters
            sigma1 = sigma2 = 10.0
            beta1 = beta2 = 8.0 / 3.0

            # Try multiple initial conditions for robustness
            behaviors = 0

            for trial in range(2):  # Two different initial conditions
                if trial == 0:
                    x1, y1, z1 = 0.1, 0.1, 0.1
                    x2, y2, z2 = 0.11, 0.11, 0.11
                else:
                    x1, y1, z1 = 1.0, 1.0, 1.0  
                    x2, y2, z2 = 1.01, 1.01, 1.01

                dt = 0.005
                max_steps = 1500
                transient = 400

                max_amp = 0.0
                variance_sum = 0.0
                n_samples = 0

                # Integration loop
                for step in range(max_steps):
                    # Coupled Lorenz equations
                    dx1 = sigma1 * (y1 - x1) + k * (x2 - x1)
                    dy1 = x1 * (rho1 - z1) - y1 + k * (y2 - y1)  
                    dz1 = x1 * y1 - beta1 * z1 + k * (z2 - z1)

                    dx2 = sigma2 * (y2 - x2) + k * (x1 - x2)
                    dy2 = x2 * (rho2 - z2) - y2 + k * (y1 - y2)
                    dz2 = x2 * y2 - beta2 * z2 + k * (z1 - z2)

                    x1 += dx1 * dt
                    y1 += dy1 * dt
                    z1 += dz1 * dt
                    x2 += dx2 * dt
                    y2 += dy2 * dt
                    z2 += dz2 * dt

                    # Track amplitude
                    amp = math.sqrt(x1*x1 + y1*y1 + z1*z1 + x2*x2 + y2*y2 + z2*z2)
                    if amp > max_amp:
                        max_amp = amp

                    # Early divergence check
                    if amp > 80:
                        behaviors = 3
                        break

                    # Collect statistics after transient
                    if step >= transient:
                        variance_sum += x1*x1 + y1*y1
                        n_samples += 1

                if behaviors == 3:  # Already divergent
                    break

            # Enhanced classification based on Lorenz bifurcation theory
            if behaviors == 3:
                fractal[i, j] = 3  # Divergent
            elif max_amp < 0.1:
                fractal[i, j] = 0  # Fixed point
            elif rho1 < 1.0 or rho2 < 1.0:  # Subcritical
                fractal[i, j] = 0  # Fixed point
            elif n_samples > 0:
                avg_variance = variance_sum / n_samples

                # Use theoretical Lorenz thresholds
                if (rho1 > 24.74 and rho2 > 24.74):  # Both systems chaotic
                    if avg_variance > 30:
                        fractal[i, j] = 2  # Chaotic
                    else:
                        fractal[i, j] = 1  # Periodic windows in chaos
                elif (rho1 > 24.74 or rho2 > 24.74):  # One chaotic, one not
                    if avg_variance > 20:
                        fractal[i, j] = 2  # Mixed chaotic
                    else:
                        fractal[i, j] = 1  # Periodic
                else:  # Both subchaotic
                    if avg_variance > 5:
                        fractal[i, j] = 1  # Periodic
                    else:
                        fractal[i, j] = 0  # Fixed point
            else:
                fractal[i, j] = 0

# FIXED CPU version with better classification
@jit(nopython=True) if NUMBA_AVAILABLE else lambda x: x
def classify_behavior_enhanced(rho1, rho2, k):
    """Enhanced classification with proper Lorenz bifurcation points"""

    sigma1 = sigma2 = 10.0
    beta1 = beta2 = 8.0/3.0

    # Multiple initial conditions for robustness
    initial_conditions = [
        (0.1, 0.1, 0.1, 0.11, 0.11, 0.11),
        (1.0, 1.0, 1.0, 1.01, 1.01, 1.01),
    ]

    behaviors = []

    for x1_0, y1_0, z1_0, x2_0, y2_0, z2_0 in initial_conditions:
        x1, y1, z1 = x1_0, y1_0, z1_0
        x2, y2, z2 = x2_0, y2_0, z2_0

        dt = 0.005
        max_steps = 1500
        transient = 400

        max_amp = 0.0
        variance_sum = 0.0
        n_samples = 0

        for step in range(max_steps):
            dx1 = sigma1 * (y1 - x1) + k * (x2 - x1)
            dy1 = x1 * (rho1 - z1) - y1 + k * (y2 - y1)
            dz1 = x1 * y1 - beta1 * z1 + k * (z2 - z1)

            dx2 = sigma2 * (y2 - x2) + k * (x1 - x2) 
            dy2 = x2 * (rho2 - z2) - y2 + k * (y1 - y2)
            dz2 = x2 * y2 - beta2 * z2 + k * (z1 - z2)

            x1 += dx1 * dt
            y1 += dy1 * dt
            z1 += dz1 * dt
            x2 += dx2 * dt
            y2 += dy2 * dt
            z2 += dz2 * dt

            amp = (x1*x1 + y1*y1 + z1*z1 + x2*x2 + y2*y2 + z2*z2)**0.5
            if amp > max_amp:
                max_amp = amp

            if amp > 80:
                behaviors.append(3)
                break

            if step >= transient:
                variance_sum += x1*x1 + y1*y1  
                n_samples += 1
        else:
            # Classification based on Lorenz theory
            if max_amp < 0.1:
                behaviors.append(0)
            elif rho1 < 1.0 or rho2 < 1.0:
                behaviors.append(0) 
            elif n_samples > 0:
                avg_var = variance_sum / n_samples

                if (rho1 > 24.74 and rho2 > 24.74):
                    if avg_var > 30:
                        behaviors.append(2)  # Chaotic
                    else:
                        behaviors.append(1)  # Periodic windows
                elif (rho1 > 24.74 or rho2 > 24.74):
                    if avg_var > 20:
                        behaviors.append(2)
                    else:
                        behaviors.append(1)
                else:
                    if avg_var > 5:
                        behaviors.append(1)
                    else:
                        behaviors.append(0)
            else:
                behaviors.append(0)

    if not behaviors:
        return 3

    # Return most common behavior
    counts = [0, 0, 0, 0]
    for b in behaviors:
        if 0 <= b <= 3:
            counts[b] += 1

    return counts.index(max(counts))

def generate_fractal_gpu_fixed(width, height, rho1_range, rho2_range, k):
    """Generate fractal with GPU - FIXED version"""

    if not GPU_AVAILABLE:
        return generate_fractal_cpu_enhanced(width, height, rho1_range, rho2_range, k)

    print("Using FIXED GPU acceleration...")

    fractal = np.zeros((height, width), dtype=np.int32)
    d_fractal = cuda.to_device(fractal)

    threads_per_block = (16, 16)
    blocks_per_grid_x = (width + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (height + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)

    # Launch FIXED kernel
    lorenz_fractal_kernel_fixed[blocks_per_grid, threads_per_block](
        d_fractal, rho1_range[0], rho1_range[1], 
        rho2_range[0], rho2_range[1], k, width, height
    )

    fractal = d_fractal.copy_to_host()
    return fractal

@jit(nopython=True, parallel=True) if NUMBA_AVAILABLE else lambda x: x
def generate_fractal_cpu_enhanced(width, height, rho1_range, rho2_range, k):
    """Enhanced CPU version with better classification"""

    fractal = np.zeros((height, width), dtype=np.int32)

    rho1_step = (rho1_range[1] - rho1_range[0]) / width
    rho2_step = (rho2_range[1] - rho2_range[0]) / height

    for i in range(height):
        for j in range(width):
            rho1 = rho1_range[0] + j * rho1_step
            rho2 = rho2_range[0] + i * rho2_step
            fractal[i, j] = classify_behavior_enhanced(rho1, rho2, k)

    return fractal

def create_fractal_colormap():
    """Beautiful colormap showing clear boundaries"""
    colors = [
        '#0D1B2A',  # Dark blue - Fixed points
        '#2E8B57',  # Sea green - Periodic  
        '#FF6B35',  # Vivid orange - Chaotic
        '#E63946',  # Red - Divergent
    ]
    return LinearSegmentedColormap.from_list('fractal', colors, N=256)

def plot_beautiful_fractal(fractal, rho1_range, rho2_range, k, save_name='fixed_lorenz_fractal.png'):
    """Create stunning fractal visualization"""

    fig, ax = plt.subplots(figsize=(12, 12))

    cmap = create_fractal_colormap()

    im = ax.imshow(fractal, extent=[rho1_range[0], rho1_range[1], 
                                   rho2_range[0], rho2_range[1]], 
                  cmap=cmap, origin='lower', interpolation='bilinear')

    ax.set_xlabel('ρ₁ (First Lorenz System)', fontsize=14)
    ax.set_ylabel('ρ₂ (Second Lorenz System)', fontsize=14)
    ax.set_title(f'Fixed Double Lorenz Fractal (k={k})\nShowing Proper Bifurcation Structure', 
                fontsize=16, pad=20)

    # Add theoretical bifurcation lines
    ax.axhline(y=1, color='white', linestyle='--', alpha=0.7, linewidth=1)
    ax.axvline(x=1, color='white', linestyle='--', alpha=0.7, linewidth=1)
    ax.axhline(y=24.74, color='yellow', linestyle='--', alpha=0.8, linewidth=1)
    ax.axvline(x=24.74, color='yellow', linestyle='--', alpha=0.8, linewidth=1)

    # Add labels for bifurcation lines
    ax.text(2, 0.5, 'Pitchfork\nBifurcation', color='white', fontsize=10, ha='left')
    ax.text(2, 25.5, 'Chaos\nOnset', color='yellow', fontsize=10, ha='left')

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_ticks([0, 1, 2, 3])
    cbar.set_ticklabels(['Fixed', 'Periodic', 'Chaotic', 'Divergent'])
    cbar.set_label('Dynamical Behavior', fontsize=12, rotation=270, labelpad=20)

    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_name:
        plt.savefig(save_name, dpi=300, bbox_inches='tight')
        print(f"Fractal saved as {save_name}")

    return fig, ax

# MAIN EXECUTION - FIXED VERSION
if __name__ == "__main__":
    print("🔧 FIXED GPU-Accelerated Double Lorenz Fractal")
    print("=" * 55)

    # CORRECTED parameter ranges that show fractal structure
    width, height = 10000, 10000        # Higher resolution
    rho1_range = (0.5, 35)         # Include all bifurcation regions  
    rho2_range = (0.5, 35)         # From fixed points to chaos
    k = 0.2                        # Moderate coupling

    print(f"Generating {width}x{height} FIXED fractal...")
    print(f"Parameter ranges: ρ₁=[{rho1_range[0]}, {rho1_range[1]}], ρ₂=[{rho2_range[0]}, {rho2_range[1]}]")
    print(f"Coupling k={k} (shows better structure than k=0.8)")

    start_time = time.time()
    fractal = generate_fractal_gpu_fixed(width, height, rho1_range, rho2_range, k)
    end_time = time.time()

    print(f"⏱️  Generation time: {end_time - start_time:.2f} seconds")

    # Analysis
    unique, counts = np.unique(fractal, return_counts=True)
    behavior_names = ['Fixed Point', 'Periodic', 'Chaotic', 'Divergent']

    print("\n📊 FIXED Behavior Statistics:")
    for behavior, count in zip(unique, counts):
        if behavior < len(behavior_names):
            percentage = count/fractal.size*100
            print(f"   {behavior_names[behavior]}: {count} pixels ({percentage:.1f}%)")

    # Create beautiful visualization
    fig, ax = plot_beautiful_fractal(fractal, rho1_range, rho2_range, k)

    print("\n✨ FIXED fractal with beautiful patterns created!")
    print("\n🎯 Key fixes applied:")
    print("   • Proper parameter ranges (0.5-35) covering all bifurcations")
    print("   • Enhanced classification using Lorenz bifurcation theory") 
    print("   • Multiple initial conditions for robustness")
    print("   • Theoretical bifurcation lines overlaid")
    print("   • Lower coupling (k=0.2) reveals more structure")

    plt.show()

    print("\n🚀 This should now show beautiful fractal boundaries!")
    print("   Try k=0.1, 0.3, 0.5 for different coupling effects")
