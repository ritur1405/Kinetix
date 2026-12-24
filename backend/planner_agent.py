def planner(task):
    print("Task:",task)

    if "dataset" in task.lower():

        steps=[
            "Load the dataset",
            "Check missing values",
            "Analyze the columns",
            "Perform exploratory data analysis",
            "Find important patterns",
            "Generate conclusions" 
        ]

        print("\nPlan:")
        for i,step in enumerate(steps,1):
            print(f"{i}.{step}")
    else:
        print("I don't know how to plan this task yet.")
planner("Build a machine learning model for customer churn")