def generate_answer(question):
    return "Python is a programming language."
def reflect(answer):
    print("\nChecking the answer...")

    if len(answer)<30:
        return "Answer is too short.Improve it."
    return "Answer looks good."
def agent(question):
    print("Question:",question)
    answer=generate_answer(question)
    print("\nInitial answer:")
    print(answer)
    feedback=reflect(answer)
    print("\nReflection:")
    print(feedback)
agent("What is Python?")
