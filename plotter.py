import pandas as pd
import matplotlib.pyplot as plt
import os


class TrafficPlotter:
    """ This class handles the plotting of gathered CSV files. """

    def __init__(self):
        pass

    def plot_lane_stats(self, camera_name, csv_path):
        """
        Plots wanted CSV file.

        Args: 
            camera_name = Name of camera given by user
            csv_path = Path of CSV file to be plotted
        """
        df = pd.read_csv("speeds/"+camera_name+"/"+csv_path)
        if 'lane' not in df.columns or 'median_speed' not in df.columns or 'type' not in df.columns:
            raise ValueError(
                "CSV muss mindestens die Spalten 'lane', 'median_speed' und 'type' haben.")

        df['lane'] = df['lane'].astype(str)
        type_lane_counts = df.groupby(
            ['lane', 'type']).size().unstack(fill_value=0)

        first_timestamp = pd.to_datetime(df['timestamp'].min())
        last_timestamp = pd.to_datetime(df['timestamp'].max())
        timestr = f"Erfasster Zeitraum: {first_timestamp.strftime('%Y-%m-%d %H:%M:%S')} bis {last_timestamp.strftime('%Y-%m-%d %H:%M:%S')}"

        fig, axs = plt.subplots(1, 2, figsize=(14, 6))

        # Boxplot speed per lane
        df.boxplot(column='median_speed', by='lane', ax=axs[0])
        axs[0].set_title('Fahrzeuggeschwindigkeit pro Spur')
        axs[0].set_xlabel('Spur (Lane)')
        axs[0].set_ylabel('Geschwindigkeit (km/h)')
        axs[0].grid(True)
        axs[0].get_figure().suptitle('')

        # Bar chart of vehicle type per lane
        type_lane_counts.plot(kind='bar', stacked=True, ax=axs[1])
        axs[1].set_title('Fahrzeugtypen pro Spur')
        axs[1].set_xlabel('Spur (Lane)')
        axs[1].set_ylabel('Anzahl Fahrzeuge')
        axs[1].legend(title='Fahrzeugtyp')
        axs[1].tick_params(axis='x', rotation=0)

        plt.suptitle(timestr, fontsize=14, y=1)

        os.makedirs("plots", exist_ok=True)
        os.makedirs(f"plots/{camera_name}", exist_ok=True)
        plot_path = f"plots/{camera_name}/{camera_name}_{os.path.splitext(csv_path)[0]}.png"
        plt.savefig(plot_path)

        plt.tight_layout()
        plt.show()

    def plot_vehicle_counts(self, camera_name, vehicle_stats):
        """
        Plot vehicle counts by type as a bar chart.

        Args:
            camera_name: Name of the camera for file naming
            vehicle_stats: Dictionary from VehicleTracker.get_statistics_summary()
                          containing 'total_vehicles' and 'breakdown' keys
        """
        # Extract data from vehicle_stats
        total_vehicles = vehicle_stats['total_vehicles']
        breakdown = vehicle_stats['breakdown']

        # Prepare data for plotting
        vehicle_types = list(breakdown.keys())
        counts = list(breakdown.values())

        # Create the plot
        fig, ax = plt.subplots(figsize=(10, 6))

        # Create bar chart
        bars = ax.bar(vehicle_types, counts, color=[
                      '#2E8B57', '#4682B4', '#FF6347', '#FFD700'])

        # Customize the plot
        ax.set_title(
            f'Vehicle Count Summary - {camera_name}', fontsize=16, fontweight='bold')
        ax.set_xlabel('Vehicle Type', fontsize=12)
        ax.set_ylabel('Number of Vehicles', fontsize=12)
        ax.grid(True, alpha=0.3)

        # Add value labels on top of bars
        for bar, count in zip(bars, counts):
            if count > 0:  # Only show label if count > 0
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        str(count), ha='center', va='bottom', fontweight='bold')

        # Add total count as subtitle
        ax.text(0.5, 0.95, f'Total Vehicles Detected: {total_vehicles}',
                transform=ax.transAxes, ha='center', fontsize=14, fontweight='bold')

        # Ensure directory exists
        os.makedirs("plots", exist_ok=True)
        os.makedirs(f"plots/{camera_name}", exist_ok=True)

        # Save the plot
        plot_path = f"plots/{camera_name}/{camera_name}_vehicle_counts.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')

        print(f"Vehicle count plot saved to: {plot_path}")

        plt.tight_layout()
        plt.show()
