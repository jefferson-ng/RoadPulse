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
            raise ValueError("CSV muss mindestens die Spalten 'lane', 'median_speed' und 'type' haben.")

        df['lane'] = df['lane'].astype(str)
        type_lane_counts = df.groupby(['lane', 'type']).size().unstack(fill_value=0)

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
