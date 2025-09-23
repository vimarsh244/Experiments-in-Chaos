Is this the best way?

Yes for “double pendulum-style” fractals: FPT/escape-time maps are standard to visualize fractal basin boundaries in dissipative chaos; long transient lifetimes produce the intricate patterns you want. Your FTLE map is complementary (local sensitivity), but FPT maps excel for basin geometry.
To go further (optional next steps):
Alternative events: use first crossing of a Poincaré section (e.g., v2=0 with dv2/dt>0) or escape radius in state space (|state| > R_escape), both common for escape-time fractals.
Multi-basin classification: color by which attractor is reached (left scroll vs right, periodic vs chaotic), then intensity by FPT for that attractor. Great for “good-looking” multistability diagrams.
Parameter-plane maps: fill an (R, v1_0) or (R, v2_0) plane via FPT or basin classification (you already have a helper to layout such grids). This condenses “coupled Chua across R.”
Adaptive bins: choose log-spaced bins between finite tmin/tmax or quantile-based bins to maximize visual contrast.
