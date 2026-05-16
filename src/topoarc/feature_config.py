"""Centralized feature extraction configuration."""

HESSIAN_CONFIG = {
    "sigmas": [1.0, 2.0, 3.0],
    "feature_prefix": "Hessian_",
}

FRACTAL_CONFIG = {
    "box_counting": {
        "min_size": 2,
        "max_size_ratio": 4,
    },
    "surface_volume_scales": [1.0, 2.0, 3.0, 4.0, 5.0],
    "minkowski_radii": [1, 2, 3, 4, 5, 6],
    "feature_prefix": "Fractal_",
    "lacunarity_box_sizes": [2, 4, 8, 16, 32],
    "local_analysis_sections": 3,
}

FEATURE_DESCRIPTIONS = {
    "Hessian_lambda1": "Largest eigenvalue, indicating the main local structure direction.",
    "Hessian_lambda2": "Middle eigenvalue, indicating the secondary direction.",
    "Hessian_lambda3": "Smallest eigenvalue, indicating the weakest direction.",
    "Hessian_vesselness": "Measure of likelihood for tubular structures.",
    "Hessian_blobness": "Measure of likelihood for blob-like structures.",
    "Hessian_structureness": "Local structural salience.",
    "Hessian_shape_index": "Descriptor of local shape.",
    "Hessian_curvedness": "Strength of local curvature.",
    "Fractal_box_counting_dimension": "Box-counting fractal dimension describing structural complexity.",
    "Fractal_surface_volume_ratio": "Surface-to-volume ratio describing compactness.",
    "Fractal_minkowski_dimension": "Minkowski dimension describing spatial filling behavior.",
    "Fractal_local_box_dimension": "Local fractal dimension describing regional complexity.",
    "Fractal_lacunarity": "Fractal lacunarity describing structural heterogeneity.",
    "Fractal_succolarity": "Permeability describing structural connectivity.",
    "Fractal_multiscale": "Multiscale fractal feature.",
    "Fractal_local_box_dim": "Local fractal dimension.",
    "Fractal_skewness": "Skewness of fractal features.",
    "Fractal_kurtosis": "Kurtosis of fractal features.",
    "Fractal_iqr": "Interquartile range of fractal features.",
}

STATS_CONFIG = {
    "percentiles": list(range(10, 100, 10)),
    "basic_stats": ["min", "max", "mean", "std"],
}
