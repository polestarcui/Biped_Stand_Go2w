import isaaclab.terrains as terrain_gen
from isaaclab.utils import configclass
from .mesh_terrains import *

@configclass
class MeshWaveTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    """Configuration for a wave terrain."""
    
    function = wave_terrain
    
    num_waves: int = 5
    """The number of sine waves across the terrain length."""
    
    amplitude_range: tuple[float, float] = (0.1, 0.3)
    """The range of the amplitude of the waves (min, max). scaled by difficulty."""
    
    resolution: float = 0.1
    """The grid resolution in meters. Smaller values = smoother waves but more polygons."""
    
    add_noise: bool = False
    """Whether to add random noise on top of the waves."""
    
    noise_step: float = 0.005
    """The height quantization step for noise (if enabled)."""