def search(query):
    return f"""
Search results for: {query}

1. Result one
2. Result two
3. Result three
"""


def agent(question):

    print("User:", question)

    if "search" in question.lower() or "latest" in question.lower():

        print("Agent decided: I need the search tool.")

        result = search(question)

        print("Tool result:")
        print(result)

    else:

        print("Agent decided: I don't need the search tool.")


agent("Search for the latest AI developments")