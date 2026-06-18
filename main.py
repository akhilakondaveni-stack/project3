# main.py
# Entry point for my AI Recommendation System (Project 3 - DecodeLabs)
# Run with: python main.py

from dataset import JOB_ROLES
from recommender import Recommender

history = []  # stores past searches so I can show them later


def get_user_skills():
    text = input("\nEnter your skills separated by commas (e.g. python, sql, aws): ")
    skills = [s.strip().lower() for s in text.split(",") if s.strip() != ""]
    return skills


def show_recommendations(results):
    print("\n--- Top Recommendations ---")

    # if every score is 0, none of the tags matched anything in the dataset
    if all(score == 0 for name, score in results):
        print("No good matches found. Try entering different skills.")
    else:
        for i in range(len(results)):
            name, score = results[i]
            percent = round(score * 100, 1)
            print(f"{i+1}. {name} - {percent}% match")

    print("----------------------------\n")


def show_history():
    if len(history) == 0:
        print("\nNo history yet, try a search first.\n")
        return

    print("\n--- Past Searches ---")
    for i in range(len(history)):
        skills, results = history[i]
        print(f"\nSearch {i+1}: {', '.join(skills)}")
        for name, score in results:
            print(f"   {name} - {round(score*100,1)}%")
    print("----------------------\n")


def main():
    print("Welcome to my Tech Stack Recommender (Project 3)")
    engine = Recommender(JOB_ROLES)

    while True:
        print("1. Get Recommendations")
        print("2. View History")
        print("3. Exit")
        choice = input("Choose an option: ").strip()

        if choice not in ["1", "2", "3"]:
            print("Invalid choice, try again.")
            continue

        if choice == "1":
            skills = get_user_skills()
            if len(skills) == 0:
                print("Please enter at least one skill.")
                continue
            results = engine.recommend(skills, top_n=3)
            show_recommendations(results)
            history.append((skills, results))

        elif choice == "2":
            show_history()

        elif choice == "3":
            print("Thanks for using the app. Bye!")
            break

        else:
            print("Invalid choice, try again.")


if __name__ == "__main__":
    main()