
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import time

# GPU-accelerated version using Numba CUDA
try:
    from numba import cuda, jit
    import math
    GPU_AVAILABLE = cuda.is_available()
    print(f"CUDA available: {GPU_AVAILABLE}")
except ImportError:
    print("Numba not available, using optimized CPU version")
    GPU_AVAILABLE = False

# CUDA kernel for GPU acceleration
if GPU_AVAILABLE:
    @cuda.jit
    def lorenz_fractal_kernel(fractal, rho1_min, rho1_max, rho2_min, rho2_max, k, width, height):
        """CUDA kernel for parallel fractal computation"""

        # Thread indices
        i, j = cuda.grid(2)

        if i < height and j < width:
            # Parameter values for this pixel
            rho1 = rho1_min + j * (rho1_max - rho1_min) / width
            rho2 = rho2_min + i * (rho2_max - rho2_min) / height

            # Lorenz parameters
            sigma1 = sigma2 = 10.0
            beta1 = beta2 = 8.0 / 3.0

            # Initial conditions
            x1, y1, z1 = 1.0, 1.0, 1.0
            x2, y2, z2 = 1.01, 1.01, 1.01

            dt = 0.01
            max_steps = 800
            transient = 200

            max_amplitude = 0.0
            variance_accumulator = 0.0

            # Integration loop
            for step in range(max_steps):
                # Coupled Lorenz equations
                dx1 = sigma1 * (y1 - x1) + k * (x2 - x1)
                dy1 = x1 * (rho1 - z1) - y1 + k * (y2 - y1)
                dz1 = x1 * y1 - beta1 * z1 + k * (z2 - z1)

                dx2 = sigma2 * (y2 - x2) + k * (x1 - x2)
                dy2 = x2 * (rho2 - z2) - y2 + k * (y1 - y2)
                dz2 = x2 * y2 - beta2 * z2 + k * (z1 - z2)

                # Update states
                x1 += dx1 * dt
                y1 += dy1 * dt
                z1 += dz1 * dt
                x2 += dx2 * dt
                y2 += dy2 * dt
                z2 += dz2 * dt

                # Track amplitude
                amplitude = math.sqrt(x1*x1 + y1*y1 + z1*z1 + x2*x2 + y2*y2 + z2*z2)
                if amplitude > max_amplitude:
                    max_amplitude = amplitude

                # Early divergence check
                if amplitude > 500:
                    fractal[i, j] = 3  # Divergent
                    return

                # Accumulate variance after transient
                if step >= transient:
                    variance_accumulator += amplitude * amplitude

            # Classify behavior
            avg_variance = variance_accumulator / (max_steps - transient)

            if max_amplitude < 0.5:
                fractal[i, j] = 0  # Fixed point
            elif avg_variance < 100:
                fractal[i, j] = 1  # Periodic
            elif avg_variance < 1000:
                fractal[i, j] = 2  # Chaotic
            else:
                fractal[i, j] = 3  # Divergent

# CPU-optimized version using Numba JIT
@jit(nopython=True)
def classify_behavior_cpu(rho1, rho2, k):
    """Fast CPU classification"""
    sigma1 = sigma2 = 10.0
    beta1 = beta2 = 8.0/3.0

    x1, y1, z1 = 1.0, 1.0, 1.0
    x2, y2, z2 = 1.01, 1.01, 1.01

    dt = 0.01
    steps = 600
    transient = 150

    max_amp = 0.0
    var_sum = 0.0

    for step in range(steps):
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

        if amp > 300:
            return 3

        if step >= transient:
            var_sum += amp * amp

    avg_var = var_sum / (steps - transient)

    if max_amp < 0.5:
        return 0
    elif avg_var < 80:
        return 1
    elif avg_var < 800:
        return 2
    else:
        return 3

def generate_fractal_gpu(width, height, rho1_range, rho2_range, k):
    """Generate fractal using GPU acceleration"""

    if not GPU_AVAILABLE:
        return generate_fractal_cpu_fast(width, height, rho1_range, rho2_range, k)

    print("Using GPU acceleration...")

    # Allocate device memory
    fractal = np.zeros((height, width), dtype=np.int32)
    d_fractal = cuda.to_device(fractal)

    # CUDA execution configuration
    threads_per_block = (16, 16)
    blocks_per_grid_x = (width + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (height + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)

    # Launch kernel
    lorenz_fractal_kernel[blocks_per_grid, threads_per_block](
        d_fractal, rho1_range[0], rho1_range[1], 
        rho2_range[0], rho2_range[1], k, width, height
    )

    # Copy result back
    fractal = d_fractal.copy_to_host()
    return fractal

@jit(nopython=True, parallel=True)
def generate_fractal_cpu_fast(width, height, rho1_range, rho2_range, k):
    """Fast CPU fractal generation"""

    fractal = np.zeros((height, width), dtype=np.int32)

    rho1_step = (rho1_range[1] - rho1_range[0]) / width
    rho2_step = (rho2_range[1] - rho2_range[0]) / height

    for i in range(height):
        for j in range(width):
            rho1 = rho1_range[0] + j * rho1_step
            rho2 = rho2_range[0] + i * rho2_step
            fractal[i, j] = classify_behavior_cpu(rho1, rho2, k)

    return fractal

def create_spectacular_colormap():
    """Create a stunning colormap for visualization"""
    colors = [
        '#0B0C2A',  # Deep space blue - Fixed points
        '#1B4332',  # Forest green - Periodic
        '#FF6B35',  # Vibrant orange - Chaotic
        '#FF006E',  # Electric pink - Divergent
        '#8338EC'   # Purple - Special cases
    ]
    return LinearSegmentedColormap.from_list('spectacular', colors, N=256)

def visualize_spectacular_fractal(fractal, rho1_range, rho2_range, k, title_suffix=""):
    """Create stunning visualization"""

    fig, ax = plt.subplots(figsize=(14, 14))

    # Apply colormap
    cmap = create_spectacular_colormap()

    # Create the plot with high quality interpolation
    im = ax.imshow(fractal, extent=[rho1_range[0], rho1_range[1], 
                                   rho2_range[0], rho2_range[1]], 
                  cmap=cmap, origin='lower', interpolation='bicubic',
                  aspect='equal')

    # Styling
    ax.set_xlabel('ρ₁ (First Lorenz Parameter)', fontsize=16, color='white')
    ax.set_ylabel('ρ₂ (Second Lorenz Parameter)', fontsize=16, color='white')
    ax.set_title(f'Double Lorenz Attractor Fractal\nCoupling k={k} {title_suffix}', 
                fontsize=18, color='white', pad=20)

    # Dark theme
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.yaxis.set_tick_params(color='white')
    cbar.ax.yaxis.set_ticklabels(['Fixed', 'Periodic', 'Chaotic', 'Divergent'], 
                                color='white', fontsize=12)
    cbar.set_label('Dynamical Regime', rotation=270, labelpad=25, 
                   color='white', fontsize=14)

    plt.tight_layout()
    return fig, ax

# Example usage and demonstration
if __name__ == "__main__":
    print("🚀 GPU-Accelerated Double Lorenz Fractal Generator")
    print("=" * 50)

    # Parameters
    width, height = 10000, 10000  # Start with moderate resolution
    rho1_range = (1, 50)     # Interesting parameter range
    rho2_range = (1, 50)

    # Generate fractal
    k = 0.1
    print(f"Generating {width}x{height} fractal with k={k}...")

    start_time = time.time()
    fractal = generate_fractal_cpu_fast(width, height, rho1_range, rho2_range, k)
    end_time = time.time()

    print(f"⏱️  Generation time: {end_time - start_time:.2f} seconds")

    # Analysis
    unique, counts = np.unique(fractal, return_counts=True)
    behavior_names = ['Fixed Point', 'Periodic', 'Chaotic', 'Divergent']

    print("\n📊 Behavior Statistics:")
    for behavior, count in zip(unique, counts):
        if behavior < len(behavior_names):
            print(f"   {behavior_names[behavior]}: {count} pixels ({count/fractal.size*100:.1f}%)")

    # Visualize
    fig, ax = visualize_spectacular_fractal(fractal, rho1_range, rho2_range, k)

    print("\n✨ Fractal visualization created!")
    print("💾 Saving as 'lorenz_fractal.png'...")

    plt.savefig('lorenz_fractal.png', dpi=300, bbox_inches='tight', 
                facecolor='black', edgecolor='none')

    plt.show()

    print("\n🎨 Beautiful fractal complete!")
