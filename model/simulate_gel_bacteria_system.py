# SPDX-License-Identifier: GPL-3.0-or-later
import re
import os
import sys
import argparse
import random
import numpy as np
import json
import shutil
from skimage.io import imsave
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

from cc3d import CompuCellSetup
from cc3d.core.XMLUtils import ElementCC3D
from cc3d.core.PySteppables import SteppableBasePy, MitosisSteppableBase
from cc3d.cpp import CompuCellExtraModules

# ---------------------------
# Constants
# ---------------------------

kB = 1.380649e-23
T = 310.25

# ---------------------------
# XML-like configuration
# ---------------------------
def configure_simulation(
    number_of_processors = 1,
    debug_output_frequency = 10,
    potts_dimensions = {"x": 96, "y": 96, "z": 96},
    potts_steps = 100000,
    potts_temperature = 1.0,
    neighbor_order = 1,
    bacteria_rotation_criterion = 0.0,
    bacteria_rotation_amplitude = 0.0,
    bacteria_translation_amplitude = 0.0,
    bacteria_lambda_shape = 10.0,
    allow_backward = False,
    zener_lambda_perm = 130.0,
    zener_lambda_trans = 130.0,
    zener_reference_volume = 10000.0,
    zener_tau_ret = 0.0,
    zener_lambda_com = 100.0,
    random_seed = None
):
    cc3d = ElementCC3D("CompuCell3D", {"Version": "4.6.0"})

    # Metadata
    meta = cc3d.ElementCC3D("Metadata")
    meta.ElementCC3D("NumberOfProcessors", {}, number_of_processors)
    meta.ElementCC3D("DebugOutputFrequency", {}, debug_output_frequency)

    # Potts
    potts = cc3d.ElementCC3D("Potts")
    potts.ElementCC3D("Dimensions", potts_dimensions)
    potts.ElementCC3D("Steps", {}, potts_steps)
    potts.ElementCC3D("Temperature", {}, potts_temperature)
    potts.ElementCC3D("NeighborOrder", {}, neighbor_order)
    if random_seed is not None:
        potts.ElementCC3D("RandomSeed", {}, int(random_seed))

    # Plugins
    cc3d.ElementCC3D("Plugin", {"Name": "MomentOfInertia"})

    cc3d.ElementCC3D("Plugin", {"Name": "Volume"})

    cc3d.ElementCC3D("Plugin", {"Name": "ExternalPotential"})
    
    celltype = cc3d.ElementCC3D("Plugin", {"Name": "CellType"})
    celltype.ElementCC3D("CellType", {"TypeId": 0, "TypeName": "Medium"})
    celltype.ElementCC3D("CellType", {"TypeId": 1, "TypeName": "ECOLI"})
    cc3d.ElementCC3D("Plugin", {"Name": "CenterOfMass"})
    cc3d.ElementCC3D("Plugin", {"Name": "NeighborTracker"})

    # Plugin BacteriaShapeBis
    bact = cc3d.ElementCC3D("Plugin", {"Name": "BacteriaShapeBis"})
    bact.ElementCC3D("RotationCriterion", {}, bacteria_rotation_criterion)
    bact.ElementCC3D("RotationAmplitude", {}, bacteria_rotation_amplitude)
    bact.ElementCC3D("TranslationAmplitude", {}, bacteria_translation_amplitude)
    bact.ElementCC3D("LambdaShape", {}, bacteria_lambda_shape)
    bact.ElementCC3D("AllowBackward", {}, allow_backward)
    
    # Plugin ZenerMedium (Standard Linear Solid)
    zener = cc3d.ElementCC3D("Plugin", {"Name": "ZenerMedium"})
    zener.ElementCC3D("LambdaPerm", {}, float(zener_lambda_perm))
    zener.ElementCC3D("LambdaTrans", {}, float(zener_lambda_trans))
    zener.ElementCC3D("RefVolume", {}, float(zener_reference_volume))
    zener.ElementCC3D("TauRet", {}, float(zener_tau_ret))
    zener.ElementCC3D("LambdaCOM", {}, float(zener_lambda_com))

    CompuCellSetup.setSimulationXMLDescription(cc3d)

# ---------------------------
# Steppable
# ---------------------------

def spherocylinder_volume(major_length, minor_length):
        return 0.25 * np.pi * minor_length**2 * (major_length - minor_length) + np.pi * minor_length**3 / 6.0
    
def spherocylinder_major_length(volume, minor_length):
    return 4 * volume / ( np.pi * minor_length**2 ) + minor_length / 3

class InitialLayoutSteppable(SteppableBasePy):

    def __init__(
        self, 
        frequency=1, 
        n_cells=1, 
        initial_major_length=17.0,
        minor_length=10.0,
    ):
        super().__init__(frequency)
        
        self.n_cells = n_cells
        self.initial_major_length = initial_major_length
        self.minor_length = minor_length

    def start(self):
    
        cx = self.dim.x // 2
        cy = self.dim.y // 2
        cz = self.dim.z // 2
        
        for _ in range(self.n_cells):

            cell = self.new_cell(self.ECOLI)
            
            # Random orientation axis (uniform on sphere)
            vec = np.random.randn(3)
            vec /= np.linalg.norm(vec)
            ax, ay, az = vec
            
            half_major = int(np.ceil(self.initial_major_length / 2.0)) + 1
            half_minor = self.minor_length / 2.0
            
            for dx in range(-half_major, half_major + 1):
                for dy in range(-half_major, half_major + 1):
                    for dz in range(-half_major, half_major + 1):
                        # Vector from center to point
                        rx, ry, rz = dx, dy, dz
                        # Projection along orientation axis
                        s = rx * ax + ry * ay + rz * az
                        # Radial squared distance to axis
                        r2 = rx*rx + ry*ry + rz*rz - s*s
                        
                        half_L = self.initial_major_length / 2.0
                        
                        inside = False
                        if abs(s) <= half_L - half_minor:
                            inside = (r2 <= half_minor * half_minor)
                        else:
                            ds = abs(s) - (half_L - half_minor)
                            inside = (ds*ds + r2 <= half_minor * half_minor)
                        
                        if inside:
                            x = max(0, min(self.dim.x - 1, cx + dx))
                            y = max(0, min(self.dim.y - 1, cy + dy))
                            z = max(0, min(self.dim.z - 1, cz + dz))
                            self.cell_field[x, y, z] = cell

class GrowthSteppable(SteppableBasePy):

    def __init__(
        self, 
        frequency=1, 
        initial_major_length=15.0, 
        minor_length=10.0, 
        bacteria_modulus=1000000.0,
        group_data_path="./group_metrics.csv",
        distance_data_path="./group_distance_distributions.csv",
        bacteria_data_path="./cell_metrics.csv",
        dextran_concentration=0,
        zener_lambda_perm=130.0,
        zener_lambda_trans=130.0,
        zener_reference_volume=10000.0,
        zener_tau_ret=0.0,
        outputdir="./snapshots/",
        snapshot_steps=None,
        tracking_plot=False,
        approximation_sample_frequency=1
    ):
        super().__init__(frequency)
        
        self.bacteria_model_plugin = None
        self.initial_major_length = initial_major_length
        self.minor_length = minor_length
        self.bacteria_modulus = bacteria_modulus

        self.group_data_path = group_data_path
        self.distance_data_path = distance_data_path
        self.bacteria_data_path = bacteria_data_path
        self.dextran_concentration = dextran_concentration

        self.zener_lambda_perm = zener_lambda_perm
        self.zener_lambda_trans = zener_lambda_trans
        self.zener_reference_volume = zener_reference_volume
        self.zener_tau_ret = zener_tau_ret

        self.outputdir = outputdir
        self.snapshot_steps = snapshot_steps
        self.tracking_plot = tracking_plot
        self.approximation_sample_frequency = int(approximation_sample_frequency)
        
        self.simulation_volume_history = []
        self.simulation_time_history = []
        self.simulation_solidity_history = []
        self.approximation_time_history = []
        self.approximation_colony_volume_history = []
        self.approximation_v_gyr_history = []
        self.approximation_error_history = []
        self.approximation_abs_error_history = []
        
        self.trajectories = []
        self.distance_distributions_history = []
        self.distance_bin_centers = None
        
        self.cc3d_initial_cell_volume = spherocylinder_volume(self.initial_major_length, self.minor_length)
        self.v0 = 1e-18 / self.cc3d_initial_cell_volume
        self.l0 = np.power(self.v0, 1/3)

        if os.path.exists(self.outputdir):
            shutil.rmtree(self.outputdir)
        os.makedirs(self.outputdir, exist_ok=True)

        if self.tracking_plot:
            self.tracking_dir = os.path.join(os.path.dirname(self.outputdir), "tracking")
            if os.path.exists(self.tracking_dir):
                shutil.rmtree(self.tracking_dir)
            os.makedirs(self.tracking_dir, exist_ok=True)
    
    def prepare_experimental_data(self):
        cell_metrics_df = pd.read_csv(self.bacteria_data_path)
        group_metrics_df = pd.read_csv(self.group_data_path)
        distance_df = pd.read_csv(self.distance_data_path)

        cell_metrics_df = cell_metrics_df[cell_metrics_df['Dextran concentration'] == self.dextran_concentration]
        group_metrics_df = group_metrics_df[group_metrics_df['Dextran concentration'] == self.dextran_concentration]
        distance_df = distance_df[distance_df['Dextran concentration'] == self.dextran_concentration]

        self.kpsf = cell_metrics_df['Volume'].mean()

        mean_by_time = group_metrics_df.groupby('Time step').mean(numeric_only=True)
        
        time_steps = mean_by_time.index.values
        self.time_series_seconds = (time_steps + 1) * 30 * 60

        self.raw_mean_volume_series = mean_by_time['Volume'].values
        self.mean_volume_series = self.raw_mean_volume_series / self.kpsf

        self.mean_solidity_series = mean_by_time['Solidity'].values

        distance_cols = [col for col in distance_df.columns if 'Distance' in col]
        self.mean_distance_distribution_series = distance_df.groupby('Time step')[distance_cols].mean()

        # Column names contain bin CENTERS in µm, reconstruct bin EDGES
        distance_bin_centers_um = np.array([float(re.search(r'Distance_([\d\.]+)', col).group(1)) for col in distance_cols])
        bin_width_um = distance_bin_centers_um[1] - distance_bin_centers_um[0]
        distance_edges_um = np.concatenate([
            [distance_bin_centers_um[0] - bin_width_um / 2],
            distance_bin_centers_um + bin_width_um / 2
        ])

        # Convert to voxels
        um_to_voxel_factor = np.power(self.cc3d_initial_cell_volume, 1/3)
        self.distance_bins_voxels = distance_edges_um * um_to_voxel_factor

        # Precompute centers in voxels for plotting and saving
        self.distance_bin_centers = distance_bin_centers_um * um_to_voxel_factor

        volume_conversion_factor = self.cc3d_initial_cell_volume
        self.mean_volume_series_cc3d = self.mean_volume_series * volume_conversion_factor

        # Calculate v_sliding time series for Zener model (Standard Linear Solid)
        # v_sliding relaxes towards v_global (observed colony volume) with time constant tau_ret
        if self.zener_tau_ret > 0 and len(self.time_series_seconds) > 1:
            v_sliding = np.zeros_like(self.mean_volume_series_cc3d)
            v_sliding[0] = self.mean_volume_series_cc3d[0]  # Initial condition
            for i in range(1, len(self.time_series_seconds)):
                dt = self.time_series_seconds[i] - self.time_series_seconds[i-1]
                decay = np.exp(-dt / self.zener_tau_ret)
                v_global_prev = self.mean_volume_series_cc3d[i-1]
                v_sliding[i] = v_global_prev + (v_sliding[i-1] - v_global_prev) * decay
        else:
            v_sliding = np.zeros_like(self.mean_volume_series_cc3d)

        # Zener model target volume calculation (exact formula)
        # Similar to Maxwell model but with both permanent and transient elastic contributions
        strain_perm = self.mean_volume_series_cc3d / self.zener_reference_volume
        strain_trans = (self.mean_volume_series_cc3d - v_sliding) / self.zener_reference_volume
        denominator = 1 - (self.zener_lambda_perm / self.bacteria_modulus) * strain_perm \
                        - (self.zener_lambda_trans / self.bacteria_modulus) * strain_trans
        self.mean_colony_target_volume_series = self.mean_volume_series_cc3d / denominator

    def colony_target_volume(self, mcs):
        return np.interp(mcs, self.time_series_seconds, self.mean_colony_target_volume_series)
        
    def snapshot(self, mcs):
        Z, Y, X = self.dim.z, self.dim.y, self.dim.x
        img = np.zeros((Z, Y, X), dtype=np.uint16)

        cf = self.cell_field
        for z in range(Z):
            for y in range(Y):
                for x in range(X):
                    cell = cf[x, y, z]
                    if cell is not None:
                        img[z, y, x] = cell.id

        # Save instance segmentation
        name = "snapshot_" + str(mcs).zfill(7) + ".tiff"
        imsave(os.path.join(self.outputdir, name), img.astype(np.uint8), check_contrast=False)

        coords = np.argwhere(img > 0)

        # Update histories
        total_simulation_volume = sum([cell.volume for cell in self.cell_list])

        self.simulation_time_history.append(mcs)
        self.simulation_volume_history.append(total_simulation_volume)

        solidity = self.calculate_simulation_solidity(coords)
        self.simulation_solidity_history.append(solidity)

        # Calculate and record dist for aggregation
        latest_dist = self.calculate_simulation_distance_distribution(coords)
        self.distance_distributions_history.append({
            'mcs': mcs,
            'hist': latest_dist
        })

    def compute_approximation_metrics(self):
        colony_volume = sum(cell.volume for cell in self.cell_list)
        v_gyr = float(self.zener_plugin.getThetaGlobal()) * self.zener_reference_volume
        approximation_error = np.nan
        if colony_volume > 0:
            approximation_error = (v_gyr - colony_volume) / colony_volume

        return {
            'colony_volume': colony_volume,
            'v_gyr': v_gyr,
            'approximation_error': approximation_error,
            'approximation_abs_error': abs(approximation_error) if np.isfinite(approximation_error) else np.nan
        }

    def record_approximation_metrics(self, mcs):
        metrics = self.compute_approximation_metrics()
        self.approximation_time_history.append(mcs)
        self.approximation_colony_volume_history.append(metrics['colony_volume'])
        self.approximation_v_gyr_history.append(metrics['v_gyr'])
        self.approximation_error_history.append(metrics['approximation_error'])
        self.approximation_abs_error_history.append(metrics['approximation_abs_error'])
                       
    def calculate_simulation_solidity(self, coords):
        total_volume = sum(cell.volume for cell in self.cell_list)

        if total_volume == 0 or len(coords) < 4:
            return np.nan

        try:
            hull = ConvexHull(np.array(coords), qhull_options='QJ')
            convex_hull_volume = hull.volume
        except Exception:
            return np.nan

        if convex_hull_volume == 0:
            return np.nan

        solidity = total_volume / convex_hull_volume
        return np.clip(solidity, 0, 1)

    def calculate_simulation_distance_distribution(self, coords):
        if len(coords) < 2:
            return np.zeros(len(self.distance_bins_voxels) - 1)

        # Sample points for pdist to reduce computation
        n = len(coords)
        sample_n = max(2, min(5000, n))  # Cap at 5000 points like experimental data
        indices = np.random.choice(n, sample_n, replace=False)
        sampled_coords = coords[indices]
            
        distances = pdist(sampled_coords)
        hist, _ = np.histogram(distances, bins=self.distance_bins_voxels, density=True)
        return hist

    def start(self):
        
        self.bacteria_model_plugin = CompuCellExtraModules.getBacteriaShapeBisPlugin()
        self.zener_plugin = CompuCellExtraModules.getZenerMediumPlugin()

        self.prepare_experimental_data()

        # Initialize all cells
        new_major_length = spherocylinder_major_length(self.cc3d_initial_cell_volume, self.minor_length)
        
        for cell in self.cell_list:
            cell.targetVolume = self.cc3d_initial_cell_volume
            cell.lambdaVolume = self.bacteria_modulus * self.v0 / ( 2 * cell.targetVolume * kB * T )
            
            self.bacteria_model_plugin.setMajorAxisLength(cell, new_major_length)
            self.bacteria_model_plugin.setMinorAxisLength(cell, self.minor_length)
            

    def step(self, mcs: int):
    
        target_volume_per_cell = self.colony_target_volume(mcs) / len(self.cell_list)
        new_major_length = spherocylinder_major_length(target_volume_per_cell, self.minor_length)
        
        for cell in self.cell_list:
        
            if cell.dict.get("has_divided", False):
                self.bacteria_model_plugin.setMinorAxisLength(cell, self.minor_length)
                # self.bacteria_model_plugin.updateOrientation(cell)                
                cell.dict["has_divided"] = False
            
            self.bacteria_model_plugin.setMajorAxisLength(cell, new_major_length)
            
            cell.targetVolume = target_volume_per_cell
            cell.lambdaVolume = self.bacteria_modulus * self.v0 / ( 2 * cell.targetVolume * kB * T )
            
            if cell.volume > 2 * self.cc3d_initial_cell_volume:
                
                self.shared_steppable_vars['cells_to_divide'].append(cell)
            
            if mcs % 1000 == 0:
                print(
                    "MCS:", mcs,
                    " Cell ID:", cell.id, 
                    " Volume:", cell.volume, 
                    " Target:", cell.targetVolume, 
                    " Major Length:", new_major_length,
                    " COM:", (cell.xCOM, cell.yCOM, cell.zCOM) ,
                )
        
        if self.snapshot_steps:
            if mcs > self.snapshot_steps and (mcs % self.snapshot_steps == 0):
                self.snapshot(mcs)
            
            if mcs == self.snapshot_steps + 60:
                self.snapshot(self.snapshot_steps)

            if self.tracking_plot:
                for cell in self.cell_list:
                    self.trajectories.append({
                        'mcs': mcs,
                        'cell_id': cell.id,
                        'x': cell.xCOM,
                        'y': cell.yCOM,
                        'z': cell.zCOM
                    })

        if self.approximation_sample_frequency > 0 and (mcs % self.approximation_sample_frequency == 0):
            self.record_approximation_metrics(mcs)
        
        self.last_mcs = mcs

    def finish(self):
        if self.tracking_plot:
            df = pd.DataFrame(self.trajectories)
            df.to_csv(os.path.join(self.tracking_dir, "trajectories.csv"), index=False)

        # Write metrics and distributions for aggregation into outputdir
        metrics_path = os.path.join(self.outputdir, "metrics_time_series.csv")
        metrics_df = pd.DataFrame({
            'mcs': self.simulation_time_history,
            'total_volume': self.simulation_volume_history,
            'solidity': self.simulation_solidity_history
        })
        metrics_df.to_csv(metrics_path, index=False)

        approximation_df = pd.DataFrame({
            'mcs': self.approximation_time_history,
            'colony_volume': self.approximation_colony_volume_history,
            'v_gyr': self.approximation_v_gyr_history,
            'approximation_error': self.approximation_error_history,
            'approximation_abs_error': self.approximation_abs_error_history
        })
        approximation_df.to_csv(os.path.join(self.outputdir, "approximation_time_series.csv"), index=False)

        approximation_summary_path = os.path.join(self.outputdir, "approximation_summary.csv")
        approximation_summary = pd.DataFrame([{
            'n_samples': int(len(approximation_df)),
            'mean_error': float(approximation_df['approximation_error'].mean()) if len(approximation_df) else np.nan,
            'std_error': float(approximation_df['approximation_error'].std(ddof=0)) if len(approximation_df) else np.nan,
            'mean_abs_error': float(approximation_df['approximation_abs_error'].mean()) if len(approximation_df) else np.nan,
            'max_abs_error': float(approximation_df['approximation_abs_error'].max()) if len(approximation_df) else np.nan
        }])
        approximation_summary.to_csv(approximation_summary_path, index=False)

        if self.distance_distributions_history and self.distance_bin_centers is not None:
            # Build a wide CSV: columns mcs and one column per bin center
            cols = ['mcs'] + [f"bin_{i}_{center:.6f}" for i, center in enumerate(self.distance_bin_centers)]
            rows = []
            for entry in self.distance_distributions_history:
                row = [entry['mcs']] + list(entry['hist'])
                rows.append(row)
            dist_df = pd.DataFrame(rows, columns=cols)
            dist_df.to_csv(os.path.join(self.outputdir, "distance_distributions.csv"), index=False)

class MitosisSteppable(MitosisSteppableBase):

    def __init__(self, frequency=1):
        super().__init__(frequency)
    
    def start(self):
    
        self.shared_steppable_vars['cells_to_divide'] = []

    def step(self, mcs: int):
    
        for cell in self.shared_steppable_vars['cells_to_divide']:
        
            self.divide_cell_along_minor_axis(cell)
            
        self.shared_steppable_vars['cells_to_divide'] = []

    def update_attributes(self):
    
        self.parent_cell.dict["has_divided"] = True
        self.child_cell.dict["has_divided"] = True

# ---------------------------
# Main: Configuration & Run
# ---------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CompuCell3D simulation with a JSON config file.")
    parser.add_argument("config", help="Path to the JSON configuration file.")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = json.load(f)

    simulation_params = config.get("simulation_params", {})
    initial_layout_params = config.get("initial_layout_params", {})
    growth_steppable_params = config.get("growth_steppable_params", {})
    mitosis_steppable_params = config.get("mitosis_steppable_params", {})
    
    # Copy Zener model parameters from simulation_params to growth_steppable_params
    # to avoid duplication in the config file.
    growth_steppable_params['zener_lambda_perm'] = simulation_params.get('gel_lambda_perm')
    growth_steppable_params['zener_lambda_trans'] = simulation_params.get('gel_lambda_trans')
    growth_steppable_params['zener_reference_volume'] = simulation_params.get('zener_reference_volume')
    growth_steppable_params['zener_tau_ret'] = simulation_params.get('zener_tau_ret')

    v0 = 1e-18 / spherocylinder_volume(growth_steppable_params['initial_major_length'], growth_steppable_params['minor_length'])
    l0 = np.power(v0, 1/3)
    # Compute scaled parameters for the simulation setup (Zener model)
    simulation_params['zener_lambda_perm'] = simulation_params.get('gel_lambda_perm') * v0 / ( kB * T )
    simulation_params['zener_lambda_trans'] = simulation_params.get('gel_lambda_trans') * v0 / ( kB * T )
    simulation_params['bacteria_translation_amplitude'] = simulation_params.get('e_coli_thrust_force') * l0 / ( kB * T )
    # Remove non-consumed physical parameters from simulation_params before passing to configure_simulation
    if 'gel_lambda_perm' in simulation_params:
        del simulation_params['gel_lambda_perm']
    if 'gel_lambda_trans' in simulation_params:
        del simulation_params['gel_lambda_trans']
    if 'e_coli_thrust_force' in simulation_params:
        del simulation_params['e_coli_thrust_force']

    config_dir = os.path.dirname(os.path.abspath(args.config))
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # outputdir stays relative to the config file (run directory).
    # Experimental CSVs are resolved against the repository root when present.
    if 'outputdir' in growth_steppable_params and not os.path.isabs(growth_steppable_params['outputdir']):
        growth_steppable_params['outputdir'] = os.path.join(
            config_dir, growth_steppable_params['outputdir']
        )
    for path_key in ['group_data_path', 'distance_data_path', 'bacteria_data_path']:
        if path_key not in growth_steppable_params:
            continue
        p = growth_steppable_params[path_key]
        if os.path.isabs(p):
            continue
        root_candidate = os.path.join(repo_root, p)
        if os.path.exists(root_candidate):
            growth_steppable_params[path_key] = os.path.abspath(root_candidate)
        else:
            growth_steppable_params[path_key] = os.path.abspath(os.path.join(config_dir, p))

    # Seed python and numpy RNGs if requested
    if 'random_seed' in simulation_params and simulation_params['random_seed'] is not None:
        try:
            seed_val = int(simulation_params['random_seed'])
            random.seed(seed_val)
            np.random.seed(seed_val)
        except Exception:
            pass

    # Print effective configuration (including computed parameters)
    try:
        effective_config = {
            'simulation_params': simulation_params,
            'initial_layout_params': initial_layout_params,
            'growth_steppable_params': growth_steppable_params,
            'mitosis_steppable_params': mitosis_steppable_params,
            'derived': {
                'v0': float(v0),
                'l0': float(l0)
            }
        }
        print("\n================ Effective Configuration ================")
        print(json.dumps(effective_config, indent=2, sort_keys=True))
        print("=======================================================\n")
    except Exception as e:
        print("Warning: failed to print effective configuration:", e)

    # Pass shape parameters to InitialLayoutSteppable
    initial_layout_params['initial_major_length'] = growth_steppable_params['initial_major_length']
    initial_layout_params['minor_length'] = growth_steppable_params['minor_length']

    configure_simulation(**simulation_params)

    CompuCellSetup.register_steppable(
        steppable=InitialLayoutSteppable(**initial_layout_params)
    )

    CompuCellSetup.register_steppable(
        steppable=GrowthSteppable(**growth_steppable_params)
    )

    CompuCellSetup.register_steppable(
        steppable=MitosisSteppable(**mitosis_steppable_params)
    )

    CompuCellSetup.run()

