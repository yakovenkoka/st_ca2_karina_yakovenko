import config
from data import load_data, compute_bins, balance_data
import explore


def main():
    session = config.SESSION
    data = load_data(session)

    print(data.head())
    print(f"Loaded {len(data)} frames from {session}")
    bins, centre = explore.bin_and_plot_data(data)

    balanced_data = balance_data(data, bins)
    explore.plot_balanced_data(balanced_data, centre)


if __name__ == "__main__":
    main()