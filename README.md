# AutoStream AI Sales Agent

This project implements a conversational AI sales agent for a fictional SaaS product called AutoStream. The goal of the agent is to simulate a real-world system that can understand user intent, answer product-related questions, identify high-intent users, and convert them into qualified leads.

The system is built using LangGraph to model the workflow as a state machine, with a focus on clarity, control, and real-world applicability.

---

## Overview

The agent interacts with users through a chat interface and performs the following tasks:

* Classifies user intent into greeting, product inquiry, or high intent
* Answers questions using a local knowledge base
* Detects when a user is ready to sign up
* Collects lead information (name, email, platform)
* Triggers a lead capture function only after all required details are collected

The system is designed to behave like a structured AI workflow rather than a simple chatbot.

---
## Live Demo

You can try the application here:  
https://autostream-ai-sales-agent-ekg5qqkxg7pz3rfxaw8fyn.streamlit.app/

## How to Run the Project

1. Clone the repository

```bash
git clone <your-repo-link>
cd autostream-agent
```

2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Set up environment variables

Create a `.env` file and add your API key:

```
GOOGLE_API_KEY=your_api_key_here
```

5. Run the application

```bash
streamlit run app.py
```

The application will be available at http://localhost:8501

---

## System Architecture

### Why LangGraph

LangGraph was chosen because it allows the agent to be designed as an explicit state machine. Each step in the interaction is represented as a node, and transitions between nodes are controlled using clear routing logic.

This approach makes the system easier to debug and reason about compared to traditional agent loops, where behavior is often driven implicitly by prompts.

### Workflow

The agent follows this sequence:

1. The user sends a message
2. The system classifies the intent
3. Based on the intent:

   * Greeting → handled by a simple response node
   * Product inquiry → answered using the knowledge base
   * High intent → triggers lead collection
4. During lead collection:

   * The agent asks for one field at a time
   * Information is stored in the shared state
5. Once all required fields are collected:

   * The system calls the lead capture function
   * A confirmation message is generated

### State Management

The system uses a shared state object that stores:

* Conversation history
* Current intent
* Lead information (name, email, platform)
* Whether the lead has been captured

State is maintained across turns using LangGraph’s message handling and Streamlit session state, ensuring continuity in multi-step conversations.

---

## Knowledge Base

The agent uses a local JSON file as its knowledge base. This includes:

* Pricing plans (Basic and Pro)
* Features of each plan
* Company policies
* Supported platforms
* Frequently asked questions

All product-related responses are generated using this data.

---

## Assignment Coverage

This implementation satisfies the key requirements of the assignment:

* Intent classification: greeting, product inquiry, high intent
* Knowledge-based responses using a local data source
* Structured lead collection (name, email, platform)
* Controlled tool execution after all required inputs are collected
* Multi-turn memory using a shared state
* Clear separation of logic using a graph-based architecture

---

## Demo

A short demo video showing the system in action can be found here:

<insert-video-link>

The demo includes:

* Answering a pricing question
* Detecting user intent
* Collecting lead information
* Executing the lead capture function

---

## WhatsApp Integration (Conceptual)

To deploy this system as a WhatsApp chatbot, the following architecture can be used:

* Use the WhatsApp Cloud API to receive and send messages
* Set up a webhook server using a framework like FastAPI
* Store user sessions in a database such as Redis, keyed by phone number
* For each incoming message:

  * Load the user’s state
  * Pass the message to the agent
  * Save the updated state
  * Send the response back through the API

This allows the agent to maintain context across conversations and behave consistently in a production environment.

---

## Limitations

* The knowledge system is static and does not use vector-based retrieval
* Intent classification depends on an LLM and may not always be perfect
* Lead extraction uses pattern matching and may require stricter validation for edge cases

---

## Conclusion

This project demonstrates how a structured AI agent can be built for a realistic business use case. The focus is on combining intent understanding, controlled workflows, and reliable state management to create a system that can move beyond simple conversation and perform meaningful actions.
