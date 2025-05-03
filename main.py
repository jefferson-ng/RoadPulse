import subprocess

def show_menu():
    print("1. Run Calibration to add a camera")
    print("2. Run Tracking")
    print("3. Run Speed Estimation")
    print("0. Exit")
    choice = input("Select an option (0-3): ")
    return choice

def main():
    while True:
        choice = show_menu()
        if choice == "1":
            import calibration
            calibration.main()
        elif choice == "2":
            import trackCarCount
            trackCarCount.main()
        elif choice == "3":
            import speedDetection
            speedDetection.main()
        elif choice == "0":
            print("Exiting the program.")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()