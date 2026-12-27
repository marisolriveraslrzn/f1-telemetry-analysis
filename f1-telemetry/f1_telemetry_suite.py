"""
F1 Telemetry & Strategy Analysis Suite - SUN.CODE.PSY
-----------------------------------------------------
Proyecto avanzado con FastF1 que integra:
1. Mapeo del circuito codificado por velocidad (Nivel 1).
2. Análisis de degradación de neumáticos por compuesto y stint (Nivel 2).
3. Comparativa avanzada de telemetría: Velocidad, Acelerador, Freno y Delta (Nivel 3).
"""

import os
import fastf1
import fastf1.plotting
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from fastf1 import utils

# Configuración de caché local para optimizar descargas
CACHE_DIR = "cache_f1"
os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)

# Configuración estética oscura estilo telemetría profesional
fastf1.plotting.setup_mpl(misc_mpl_mods=False, color_scheme='fastf1')


def load_session(year: int, grand_prix: str, session_type: str):
    """Carga y procesa una sesión de F1."""
    print(f"[INFO] Cargando {year} {grand_prix} ({session_type})...")
    session = fastf1.get_session(year, grand_prix, session_type)
    session.load()
    return session


# ==============================================================================
# NIVEL 1: Mapeo del circuito y visualización de velocidad
# ==============================================================================
def plot_track_speed_map(session, driver: str, save_path="01_track_speed_map.png"):
    lap = session.laps.pick_drivers(driver).pick_fastest()
    tel = lap.get_telemetry()

    x, y = tel['X'].to_numpy(), tel['Y'].to_numpy()
    speed = tel['Speed'].to_numpy()

    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0b0f19')
    ax.set_facecolor('#0b0f19')
    ax.axis('off')

    cmap = mpl.cm.plasma
    norm = plt.Normalize(speed.min(), speed.max())

    lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=4.5, capstyle='round')
    lc.set_array(speed)
    ax.add_collection(lc)
    ax.autoscale_view()

    # Marcadores de velocidad máxima y mínima
    max_idx = np.argmax(speed)
    min_idx = np.argmin(speed)
    ax.scatter(x[max_idx], y[max_idx], color='#22d3ee', s=90, zorder=5, label=f"V. Máx: {speed[max_idx]:.0f} km/h")
    ax.scatter(x[min_idx], y[min_idx], color='#f43f5e', s=90, zorder=5, label=f"V. Mín: {speed[min_idx]:.0f} km/h")

    cbar = fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label('Velocidad (km/h)', color='white', fontsize=11)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')

    ax.legend(loc='upper left', facecolor='#111827', edgecolor='#374151', labelcolor='white')
    plt.title(
        f"Mapa de Velocidad en Pista — {driver} | {session.event['EventName']} {session.event.year}",
        color='white', fontsize=13, pad=12
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, facecolor='#0b0f19')
    plt.close()
    print(f"[OK] Gráfico guardado en {save_path}")


# ==============================================================================
# NIVEL 2: Análisis de degradación de neumáticos
# ==============================================================================
def plot_tyre_degradation(session, driver: str, save_path="02_tyre_degradation.png"):
    # Filtramos vueltas rápidas limpias (sin entrada/salida de boxes ni bandera amarilla extrema)
    laps = session.laps.pick_drivers(driver).pick_quicklaps().copy()
    laps['LapTimeSeconds'] = laps['LapTime'].dt.total_seconds()

    compound_colors = {
        'SOFT': '#ef4444',
        'MEDIUM': '#eab308',
        'HARD': '#e5e7eb',
        'INTERMEDIATE': '#22c55e',
        'WET': '#3b82f6'
    }

    fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0b0f19')
    ax.set_facecolor('#111827')

    for compound, group in laps.groupby('Compound'):
        color = compound_colors.get(compound, '#a855f7')
        ax.scatter(
            group['TyreLife'],
            group['LapTimeSeconds'],
            color=color,
            label=compound,
            alpha=0.85,
            s=55,
            edgecolors='none'
        )
        # Línea de tendencia lineal simple si hay suficientes vueltas
        if len(group) >= 4:
            z = np.polyfit(group['TyreLife'], group['LapTimeSeconds'], 1)
            p = np.poly1d(z)
            x_sorted = np.sort(group['TyreLife'])
            ax.plot(x_sorted, p(x_sorted), color=color, linestyle='--', linewidth=1.8, alpha=0.8)

    ax.set_xlabel('Antigüedad del neumático (vueltas)', color='white', fontsize=11)
    ax.set_ylabel('Tiempo de vuelta (segundos)', color='white', fontsize=11)
    ax.tick_params(colors='#d1d5db')
    ax.grid(color='#1f2937', linestyle='--', linewidth=0.8)
    ax.legend(title='Compuesto', facecolor='#0b0f19', edgecolor='#374151', labelcolor='white', title_fontsize=10)

    plt.title(
        f"Degradación de Neumáticos (Ritmo de Carrera) — {driver} | {session.event['EventName']}",
        color='white', fontsize=13, pad=12
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, facecolor='#0b0f19')
    plt.close()
    print(f"[OK] Gráfico guardado en {save_path}")


# ==============================================================================
# NIVEL 3: Comparativa avanzada de telemetría (Velocidad, Acelerador, Freno, Delta)
# ==============================================================================
def plot_telemetry_comparison(session, driver1: str, driver2: str, save_path="03_telemetry_comparison.png"):
    lap1 = session.laps.pick_drivers(driver1).pick_fastest()
    lap2 = session.laps.pick_drivers(driver2).pick_fastest()

    # Cálculo del Delta de tiempo (driver2 respecto a driver1)
    delta_time, ref_tel, compare_tel = utils.delta_time(lap1, lap2)

    tel1 = lap1.get_car_data().add_distance()
    tel2 = lap2.get_car_data().add_distance()

    c1 = fastf1.plotting.get_driver_color(driver1, session=session)
    c2 = fastf1.plotting.get_driver_color(driver2, session=session)

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, facecolor='#0b0f19',
                             gridspec_kw={'height_ratios': [1.2, 2.5, 1.3, 1.0]})

    titles = [
        f"Delta de tiempo (s) [{driver2} vs {driver1}]",
        "Velocidad (km/h)",
        "Acelerador (%)",
        "Freno (On/Off)"
    ]

    for ax, title in zip(axes, titles):
        ax.set_facecolor('#111827')
        ax.tick_params(colors='#d1d5db')
        ax.grid(color='#1f2937', linestyle='--', linewidth=0.7)
        ax.set_ylabel(title, color='white', fontsize=9)

    # 1. Delta
    axes[0].plot(ref_tel['Distance'], delta_time, color='#a78bfa', linewidth=2)
    axes[0].axhline(0, color='#6b7280', linestyle=':', linewidth=1.2)
    axes[0].fill_between(ref_tel['Distance'], delta_time, 0, where=(delta_time >= 0), color=c1, alpha=0.2, label=f"Ventaja {driver1}")
    axes[0].fill_between(ref_tel['Distance'], delta_time, 0, where=(delta_time < 0), color=c2, alpha=0.2, label=f"Ventaja {driver2}")
    axes[0].legend(loc='upper right', facecolor='#0b0f19', edgecolor='#374151', labelcolor='white', fontsize=8)

    # 2. Velocidad
    axes[1].plot(tel1['Distance'], tel1['Speed'], color=c1, linewidth=2, label=f"{driver1} ({str(lap1['LapTime'])[10:19]})")
    axes[1].plot(tel2['Distance'], tel2['Speed'], color=c2, linewidth=2, label=f"{driver2} ({str(lap2['LapTime'])[10:19]})")
    axes[1].legend(loc='lower right', facecolor='#0b0f19', edgecolor='#374151', labelcolor='white', fontsize=9)

    # 3. Acelerador
    axes[2].plot(tel1['Distance'], tel1['Throttle'], color=c1, linewidth=1.6, alpha=0.9)
    axes[2].plot(tel2['Distance'], tel2['Throttle'], color=c2, linewidth=1.6, alpha=0.9)

    # 4. Freno
    axes[3].plot(tel1['Distance'], tel1['Brake'].astype(int), color=c1, linewidth=1.6, alpha=0.9)
    axes[3].plot(tel2['Distance'], tel2['Brake'].astype(int), color=c2, linewidth=1.6, alpha=0.9)
    axes[3].set_xlabel('Distancia en la vuelta (m)', color='white', fontsize=11)

    fig.suptitle(
        f"Comparativa de Telemetría: {driver1} vs {driver2} | {session.event['EventName']} {session.event.year}",
        color='white', fontsize=14, y=0.98
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, facecolor='#0b0f19')
    plt.close()
    print(f"[OK] Gráfico guardado en {save_path}")


if __name__ == "__main__":
    # Ejemplo de ejecución completa (GP de Silverstone 2024)
    qualy = load_session(2024, 'Silverstone', 'Q')
    plot_track_speed_map(qualy, driver='VER')
    plot_telemetry_comparison(qualy, driver1='VER', driver2='NOR')

    race = load_session(2024, 'Silverstone', 'R')
    plot_tyre_degradation(race, driver='VER')