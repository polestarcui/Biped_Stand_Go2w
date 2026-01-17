import isaaclab.terrains as terrain_gen

ROUGH_RAILS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(15.0, 15.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "rails": terrain_gen.MeshRailsTerrainCfg(
            proportion=0.4,
            rail_thickness_range=(2.0, 2.0),
            rail_height_range=(0.6, 0.9),
            platform_width=1.5
        ),
        "Pit": terrain_gen.MeshPitTerrainCfg(
            proportion=0.1,
            pit_depth_range=(0.6, 0.9),
            platform_width=2.0
        ),
        "boxes": terrain_gen.MeshPlaneTerrainCfg(
            proportion=0.4
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1, noise_range=(0.01, 0.03), noise_step=0.02, border_width=0.25
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
    },
)