import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
FILENAME = 'Al_LDA.ps'
Z_VALENCE = 3.0
RC_S = 2.0
RC_P = 2.20
ATOM_SYMBOL = 'Al'

# ==========================================
# DATA LOADING
# ==========================================
try:
    # Use pandas to easily read the space-delimited file, skipping the comment line
    df = pd.read_csv(
        FILENAME,
        comment='#',          # Treat lines starting with '#' as comments
        delim_whitespace=True, # Use whitespace as the delimiter
        header=None,           # The file has no header row
        names=['r', 'V_ion_s', 'V_ion_p', 'u_3s_ae', 'u_3s_ps', 'u_3p_ae', 'u_3p_ps']
    )
    print(f"Successfully loaded data from '{FILENAME}'.")
    print(f"Data has {len(df)} rows.")
except FileNotFoundError:
    print(f"Error: The file '{FILENAME}' was not found in the current directory.")
    exit()
except Exception as e:
    print(f"An error occurred while reading the file: {e}")
    exit()

# ==========================================
# PLOTTING
# ==========================================

# Create a figure with two subplots, arranged vertically
# figsize controls the overall size of the window
fig, axes = plt.subplots(2, 1, figsize=(10, 12))
fig.suptitle(f'{ATOM_SYMBOL} LDA Pseudopotential Analysis', fontsize=16)

# --- Plot 1: Ionic Pseudopotentials ---
ax1 = axes[0]
r = df['r']

# Plot the s and p channel pseudopotentials
ax1.plot(r, df['V_ion_s'], label='$V_{ion, s}(r)$', color='blue', linewidth=2)
ax1.plot(r, df['V_ion_p'], label='$V_{ion, p}(r)$', color='red', linewidth=2)

# Plot the asymptotic Coulomb potential for comparison
r_asymptotic = r[r > 1.0] # Avoid plotting the singularity at r=0
ax1.plot(r_asymptotic, -Z_VALENCE / r_asymptotic, 
         label=f'$-Z_{{val}}/r = -{Z_VALENCE}/r$', 
         color='black', linestyle='--', dashes=(5, 5))

# Add vertical lines for the cutoff radii
ax1.axvline(x=RC_S, color='blue', linestyle=':', label=f'$r_{{c,s}} = {RC_S}$')
ax1.axvline(x=RC_P, color='red', linestyle=':', label=f'$r_{{c,p}} = {RC_P}$')

# Formatting the plot
ax1.set_title('Ionic Pseudopotentials')
ax1.set_xlabel('Radius $r$ (a.u.)')
ax1.set_ylabel('Potential (Hartree)')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.set_xlim(0, max(r.iloc[-1], 8.0)) # Limit x-axis for better visibility
ax1.set_ylim(-Z_VALENCE * 2, Z_VALENCE) # Adjust y-axis to see details

# --- Plot 2: All-Electron vs. Pseudo Wavefunctions ---
ax2 = axes[1]

# Plot s-channel wavefunctions
ax2.plot(r, df['u_3s_ae'], label='$u_{3s, AE}$', color='dodgerblue', linestyle='-', linewidth=2)
ax2.plot(r, df['u_3s_ps'], label='$u_{3s, PS}$', color='cyan', linestyle='--', linewidth=2.5, dashes=(4, 2))

# Plot p-channel wavefunctions
ax2.plot(r, df['u_3p_ae'], label='$u_{3p, AE}$', color='firebrick', linestyle='-', linewidth=2)
ax2.plot(r, df['u_3p_ps'], label='$u_{3p, PS}$', color='orange', linestyle='--', linewidth=2.5, dashes=(4, 2))

# Add vertical lines for the cutoff radii
ax2.axvline(x=RC_S, color='blue', linestyle=':')
ax2.axvline(x=RC_P, color='red', linestyle=':')

# Add a horizontal line at y=0 to highlight the nodes
ax2.axhline(0, color='black', linewidth=0.5)

# Formatting the plot
ax2.set_title('All-Electron (AE) vs. Pseudo (PS) Wavefunctions')
ax2.set_xlabel('Radius $r$ (a.u.)')
ax2.set_ylabel('Wavefunction $u(r)$')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.set_xlim(0, max(r.iloc[-1], 8.0))

# ==========================================
# DISPLAY AND SAVE
# ==========================================
plt.tight_layout(rect=[0, 0, 1, 0.96]) # Adjust layout to make room for suptitle
plt.savefig(f'{ATOM_SYMBOL}_psp_analysis.png', dpi=300)
print(f"Plot saved as '{ATOM_SYMBOL}_psp_analysis.png'.")
plt.show()