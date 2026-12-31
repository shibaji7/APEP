"""
JGR-Style Analysis: SKY and RSF Data Comparison for 08 Apr 2024 Eclipse

This module compares SKY (directional Doppler) and RSF (range-spectral) data
from WSMR (White Sands) during the April 8, 2024 eclipse event (17:55-20:00 UT).

Key features:
- Load SKY and RSF files for same time periods
- Separate by polarization (O/X mode) from RSF data
- Separate by frequency
- Compare virtual height profiles
"""

import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import datetime as dt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from pynasonde.digisonde.parsers.sky import SkyExtractor
from pynasonde.digisonde.parsers.rsf import RsfExtractor
from pynasonde.digisonde.digi_plots import RsfIonogram
from pynasonde.digisonde.digi_utils import get_digisonde_info

from apep.jgr.style import apply_jgr_style


def parse_sky_time(path: Path) -> dt.datetime:
    """Parse timestamp from SKY filename."""
    stem = path.stem
    parts = stem.split("_")
    token = parts[1]
    year = int(token[:4])
    doy = int(token[4:7])
    hh = int(token[7:9])
    mm = int(token[9:11])
    ss = int(token[11:13])
    base = dt.datetime(year, 1, 1) + dt.timedelta(days=doy - 1)
    return base.replace(hour=hh, minute=mm, second=ss)


def parse_rsf_time(path: Path) -> dt.datetime:
    """Parse timestamp from RSF filename."""
    stem = path.stem
    parts = stem.split("_")
    token = parts[1]
    year = int(token[:4])
    doy = int(token[4:7])
    hh = int(token[7:9])
    mm = int(token[9:11])
    ss = int(token[11:13])
    base = dt.datetime(year, 1, 1) + dt.timedelta(days=doy - 1)
    return base.replace(hour=hh, minute=mm, second=ss)


def select_files_in_window(folder: Path, ext: str, start: dt.datetime, end: dt.datetime, time_parser):
    """Select files within time window."""
    files = sorted(folder.glob(f"*.{ext}"))
    times = [time_parser(f) for f in files]
    filtered = [f for f, t in zip(files, times) if start <= t <= end]
    return filtered


def load_sky_data(sky_file: Path) -> pd.DataFrame:
    """Load and parse SKY file."""
    extractor = SkyExtractor(
        str(sky_file),
        extract_time_from_name=True,
        extract_stn_from_name=True
    )
    extractor.extract()
    return extractor.to_pandas()


def load_rsf_data(rsf_file: Path) -> pd.DataFrame:
    """Load and parse RSF file."""
    extractor = RsfExtractor(
        str(rsf_file),
        extract_time_from_name=True,
        extract_stn_from_name=True
    )
    extractor.extract()
    return extractor.to_pandas()


def analyze_rsf_by_polarization(rsf_df: pd.DataFrame):
    """Analyze RSF data separated by O/X polarization."""
    o_mode = rsf_df[rsf_df['pol'] == 'O']
    x_mode = rsf_df[rsf_df['pol'] == 'X']
    
    print(f"\n=== RSF Polarization Analysis ===")
    print(f"Total records: {len(rsf_df)}")
    print(f"O-mode records: {len(o_mode)} ({100*len(o_mode)/len(rsf_df):.1f}%)")
    print(f"X-mode records: {len(x_mode)} ({100*len(x_mode)/len(rsf_df):.1f}%)")
    print(f"\nO-mode frequency range: {o_mode['frequency_reading'].min()/1e6:.2f} - {o_mode['frequency_reading'].max()/1e6:.2f} MHz")
    print(f"X-mode frequency range: {x_mode['frequency_reading'].min()/1e6:.2f} - {x_mode['frequency_reading'].max()/1e6:.2f} MHz")
    print(f"\nO-mode height range: {o_mode['height'].min():.0f} - {o_mode['height'].max():.0f} km")
    print(f"X-mode height range: {x_mode['height'].min():.0f} - {x_mode['height'].max():.0f} km")
    
    return o_mode, x_mode


def analyze_rsf_by_frequency(rsf_df: pd.DataFrame, n_bands: int = 4):
    """Split RSF data into frequency bands."""
    freq = rsf_df['frequency_reading'].values / 1e6  # MHz
    freq_min, freq_max = freq.min(), freq.max()
    
    bands = np.linspace(freq_min, freq_max, n_bands + 1)
    print(f"\n=== RSF Frequency Bands ===")
    print(f"Total range: {freq_min:.2f} - {freq_max:.2f} MHz")
    
    band_data = []
    for i in range(n_bands):
        f_low, f_high = bands[i], bands[i+1]
        mask = (freq >= f_low) & (freq < f_high)
        band_df = rsf_df[mask]
        band_data.append(band_df)
        print(f"Band {i+1}: {f_low:.1f}-{f_high:.1f} MHz: {len(band_df)} records")
    
    return band_data, bands


def plot_rsf_height_profile(rsf_df: pd.DataFrame, time_label: str, output_dir: Path):
    """Plot RSF virtual height profiles separated by polarization (O vs X)."""
    apply_jgr_style(fontsize=8, tick_size=6, line_width=0.8)
    
    fig, axes = plt.subplots(1, 2, figsize=(8, 6), sharey=True)
    
    for ax, pol in zip(axes, ['O', 'X']):
        data = rsf_df[rsf_df['pol'] == pol]
        if len(data) == 0:
            ax.text(0.5, 0.5, f"No {pol}-mode data", transform=ax.transAxes, ha="center")
            continue
        
        freq_mhz = data['frequency_reading'].values / 1e6
        height = data['height'].values
        amplitude = data['amplitude'].values
        
        freq_unique = np.unique(freq_mhz)
        
        for f in freq_unique:
            if f < 2 or f > 12:
                continue
            f_mask = freq_mhz == f
            h_f = height[f_mask]
            amp_f = amplitude[f_mask]
            
            valid = amp_f > 0
            if np.sum(valid) > 0:
                ax.scatter(h_f[valid], [f] * np.sum(valid), c=amp_f[valid], 
                          cmap='viridis', s=2, alpha=0.5, norm=LogNorm(vmin=0.1, vmax=50))
        
        ax.set_xlabel("Virtual Height (km)", fontsize=8)
        ax.set_ylabel("Frequency (MHz)", fontsize=8)
        ax.set_title(f"{pol}-mode", fontsize=9)
        ax.set_ylim(2, 12)
        ax.grid(True, alpha=0.3)
    
    fig.suptitle(f"RSF Height Profiles - {time_label}", fontsize=10, fontweight="bold")
    plt.tight_layout()
    
    out_file = output_dir / f"rsf_height_profile_{time_label.replace(':', '').replace(' ', '_')}.png"
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_file}")
    plt.close(fig)


def plot_sky_skymap(sky_df: pd.DataFrame, time_label: str, output_dir: Path):
    """Plot SKY data as directional skymap."""
    apply_jgr_style(fontsize=8, tick_size=6, line_width=0.8)
    
    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(projection="polar"))
    
    x = sky_df['x_coord'].values
    y = sky_df['y_coord'].values
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)
    
    dop = sky_df['spect_dop_freq'].values
    
    sc = ax.scatter(theta, r, c=dop, cmap='Spectral', s=5, alpha=0.7,
                    vmin=-0.3, vmax=0.3)
    
    ax.set_rmax(8)
    ax.set_title(f"SKY Doppler Map - {time_label}", fontsize=9, pad=10)
    
    cbar = plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.1)
    cbar.set_label("Doppler Freq (MHz)", fontsize=7)
    
    plt.tight_layout()
    
    out_file = output_dir / f"sky_doppler_{time_label.replace(':', '').replace(' ', '_')}.png"
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_file}")
    plt.close(fig)


def create_direction_ionogram(rsf_df: pd.DataFrame, time_label: str, output_dir: Path):
    """Create direction-coded ionogram using RsfIonogram class."""
    apply_jgr_style(fontsize=8, tick_size=6, line_width=0.8)
    
    # Filter out noise at ~7 MHz band
    freq_mhz = rsf_df['frequency_reading'].values / 1e6
    height = rsf_df['height'].values
    amplitude = rsf_df['amplitude'].values
    
    noise_mask = (freq_mhz >= 6.5) & (freq_mhz <= 7.5) & (amplitude < 3) & (height > 200)
    rsf_df_filtered = rsf_df[~noise_mask]
    
    r = RsfIonogram(figsize=(5, 4), font_size=8)
    r.add_direction_ionogram(
        rsf_df_filtered,
        ylim=[80, 450],
        xlim=[2, 12],
        xticks=[2, 3, 5, 7, 10, 12],
        text=f"WSMR {time_label} UT",
        lower_plimit=3,
        ms=2.0,
    )
    
    out_file = output_dir / f"rsf_direction_{time_label.replace(':', '')}.png"
    r.save(str(out_file))
    r.close()
    print(f"Saved: {out_file}")
    return out_file


def create_3x3_stacked_panel(data_folder: Path, output_path: Path):
    """Create 3x3 stacked panel for specific times during eclipse using RsfIonogram."""
    from pynasonde.digisonde.digi_plots import RsfIonogram
    import tempfile
    import os
    
    target_times = [
        (17, 54),
        (18, 30),
        (19, 18),
        (19, 30),
        (19, 42),
        (19, 54),
    ]
    
    rsf_files = sorted(data_folder.glob("*.RSF"))
    
    def get_closest_rsf(hh, mm):
        target = dt.datetime(2024, 4, 8, hh, mm)
        closest = min(rsf_files, key=lambda f: abs((parse_rsf_time(f) - target).total_seconds()))
        return closest
    
    apply_jgr_style(fontsize=7, tick_size=5, line_width=0.6)
    
    # Generate each ionogram individually and save temporarily
    temp_files = []
    
    for idx, (hh, mm) in enumerate(target_times):
        rsf_file = get_closest_rsf(hh, mm)
        
        try:
            rsf_df = load_rsf_data(rsf_file)
            
            # Filter out noise at ~7 MHz band
            freq_mhz = rsf_df['frequency_reading'].values / 1e6
            height = rsf_df['height'].values
            amplitude = rsf_df['amplitude'].values
            
            noise_mask = (freq_mhz >= 6.5) & (freq_mhz <= 7.5) & (amplitude < 3) & (height > 200)
            rsf_df_filtered = rsf_df[~noise_mask]
            
            # Save individual ionogram to temp file
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                tmp_file = tmp.name
            
            r = RsfIonogram(figsize=(3, 2.5), font_size=6)
            r.add_direction_ionogram(
                rsf_df_filtered,
                ylim=[80, 450],
                xlim=[2, 12],
                text=f"{hh:02d}:{mm:02d} UT",
                lower_plimit=3,
                ms=0.8,
            )
            r.save(tmp_file)
            temp_files.append((tmp_file, hh, mm, idx))
            r.close()
            
        except Exception as e:
            print(f"Error creating ionogram for {hh}:{mm}: {e}")
    
    # Now create 3x3 figure by loading and arranging the temp images
    from matplotlib.image import imread
    import imageio.v2 as imageio
    
    fig, axes = plt.subplots(3, 3, figsize=(9, 8), sharex=True, sharey=True)
    axes = axes.flatten()
    
    legend_patches = []
    category_labels = ['Vo-', 'Vo+', 'X-', 'X+', 'NNE', 'E', 'NNW', 'W', 'SSW']
    category_colors = ['#8B0000', '#FF6F61', '#006400', '#90EE90', '#0000CD', '#4169E1', '#1E90FF', '#FFD700', '#FF8C00']
    
    for label, color in zip(category_labels, category_colors):
        legend_patches.append(plt.Line2D([0], [0], marker='s', color='w', 
                        markerfacecolor=color, markersize=8, label=label))
    
    for idx, (tmp_file, hh, mm, original_idx) in enumerate(temp_files):
        try:
            img = imread(tmp_file)
            ax = axes[idx]
            ax.imshow(img, extent=[2, 12, 450, 80], aspect='auto')
            ax.set_xlim(2, 12)
            ax.set_ylim(450, 80)
            ax.set_xlabel("Frequency (MHz)", fontsize=6)
            ax.set_ylabel("Height (km)", fontsize=6)
            ax.set_title(f"({chr(65+idx)}) {hh:02d}:{mm:02d} UT", fontsize=7, fontweight='bold')
            ax.grid(True, alpha=0.2)
        except Exception as e:
            axes[idx].text(0.5, 0.5, f"Error: {e}", transform=axes[idx].transAxes, ha="center", fontsize=6)
    
    # Add legend to first panel
    axes[0].legend(handles=legend_patches, loc='upper right', fontsize=5, ncol=2, framealpha=0.9)
    
    # Hide unused subplots
    for idx in range(len(target_times), 9):
        axes[idx].axis('off')
    
    # Clean up temp files
    for tmp_file, _, _, _ in temp_files:
        try:
            os.unlink(tmp_file)
        except:
            pass
    
    fig.suptitle("Direction-Coded RSF Ionograms - WSMR (08 Apr 2024 Eclipse)", 
                 fontsize=10, fontweight="bold")
    plt.tight_layout()
    
    out_file = output_path / "rsf_direction_3x3_panel.png"
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_file}")
    plt.close(fig)


def create_comparison_analysis(output_dir: str = "manuscript_figures/jgr/rsf_analysis"):
    """Main function to create comparison analysis for April 8, 2024 eclipse."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    data_folder = Path("/tmp/chakras4/Crucial X9/APEP/AFRL_Digisondes/Digisonde Files/WSMR_DPS4D_2024_04_08")
    
    start_time = dt.datetime(2024, 4, 8, 17, 45)
    end_time = dt.datetime(2024, 4, 8, 20, 0)
    
    print("=" * 60)
    print("SKY-RS Analysis for April 8, 2024 Eclipse")
    print(f"Time window: {start_time} - {end_time} UT")
    print("=" * 60)
    
    sky_files = select_files_in_window(data_folder, "SKY", start_time, end_time, parse_sky_time)
    rsf_files = select_files_in_window(data_folder, "RSF", start_time, end_time, parse_rsf_time)
    
    print(f"\nFound {len(sky_files)} SKY files and {len(rsf_files)} RSF files")
    
    # Process SKY files
    print("\n--- Processing SKY files ---")
    for i, sky_file in enumerate(sky_files):
        sky_time = parse_sky_time(sky_file)
        time_label = sky_time.strftime("%H%M")
        
        try:
            sky_df = load_sky_data(sky_file)
            print(f"SKY {time_label}: {len(sky_df)} records, freq={sky_df['sampl_freq'].unique()}")
            plot_sky_skymap(sky_df, time_label, output_path)
        except Exception as e:
            print(f"Error loading SKY {time_label}: {e}")
    
    # Process RSF files - create combined panel for all times
    print("\n--- Processing RSF files ---")
    
    # Find matching RSF times closest to SKY times
    rsf_times = [parse_rsf_time(f) for f in rsf_files]
    
    # Create combined RSF panel plot (O and X modes)
    apply_jgr_style(fontsize=7, tick_size=5, line_width=0.6)
    n_times = min(len(sky_files), 8)
    fig, axes = plt.subplots(n_times, 2, figsize=(7, 1.5 * n_times), sharex=True, sharey=True)
    
    if n_times == 1:
        axes = axes.reshape(1, -1)
    
    for i, sky_file in enumerate(sky_files[:n_times]):
        sky_time = parse_sky_time(sky_file)
        
        # Find closest RSF file
        closest_rsf = min(rsf_files, key=lambda f: abs((parse_rsf_time(f) - sky_time).total_seconds()))
        rsf_time = parse_rsf_time(closest_rsf)
        
        try:
            rsf_df = load_rsf_data(closest_rsf)
            
            for j, pol in enumerate(['O', 'X']):
                ax = axes[i, j]
                data = rsf_df[rsf_df['pol'] == pol]
                
                if len(data) == 0:
                    ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", fontsize=6)
                    continue
                
                freq_mhz = data['frequency_reading'].values / 1e6
                height = data['height'].values
                amplitude = data['amplitude'].values
                
                # Filter to useful range
                mask = (freq_mhz >= 2) & (freq_mhz <= 12) & (amplitude > 0)
                freq_f = freq_mhz[mask]
                height_f = height[mask]
                amp_f = amplitude[mask]
                
                if len(amp_f) > 0:
                    sc = ax.scatter(height_f, freq_f, c=amp_f, cmap='viridis', 
                                   s=1, alpha=0.3, norm=LogNorm(vmin=0.1, vmax=30))
                
                ax.set_xlim(80, 500)
                ax.set_ylim(2, 12)
                ax.grid(True, alpha=0.2)
                
                if i == 0:
                    ax.set_title(f"{pol}-mode", fontsize=7)
                if j == 0:
                    ax.set_ylabel(f"{sky_time.strftime('%H:%M')}\nFreq (MHz)", fontsize=6)
                if i == n_times - 1:
                    ax.set_xlabel("Height (km)", fontsize=6)
        
        except Exception as e:
            print(f"Error loading RSF for {sky_time}: {e}")
    
    fig.suptitle("RSF Height Profiles by O/X Mode - WSMR (08 Apr 2024)", fontsize=9, fontweight="bold")
    plt.tight_layout()
    
    out_file = output_path / "rsf_height_profiles_combined.png"
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_file}")
    plt.close(fig)
    
    print(f"\n=== Analysis complete ===")
    print(f"Output saved to: {output_path}")
    
    # Create 3x3 stacked panel for specific times
    print("\n--- Creating 3x3 direction ionogram panel ---")
    create_3x3_stacked_panel(data_folder, output_path)
    
    # Create individual direction ionograms using RsfIonogram
    print("\n--- Creating individual direction ionograms ---")
    target_times = [
        (17, 54),
        (18, 30),
        (19, 18),
        (19, 30),
        (19, 42),
        (19, 54),
    ]
    
    rsf_files = sorted(data_folder.glob("*.RSF"))
    
    def get_closest_rsf(hh, mm):
        target = dt.datetime(2024, 4, 8, hh, mm)
        closest = min(rsf_files, key=lambda f: abs((parse_rsf_time(f) - target).total_seconds()))
        return closest
    
    for hh, mm in target_times:
        rsf_file = get_closest_rsf(hh, mm)
        try:
            rsf_df = load_rsf_data(rsf_file)
            time_label = f"{hh:02d}:{mm:02d}"
            create_direction_ionogram(rsf_df, time_label, output_path)
        except Exception as e:
            print(f"Error creating direction ionogram for {hh}:{mm}: {e}")


if __name__ == "__main__":
    create_comparison_analysis()
