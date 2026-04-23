autostream-agent/
├── venv/                      ← virtual environment (never push this)
├── knowledge_base.json        ← RAG data store
├── rag_engine.py              ← chunk + embed + search
├── tools.py                   ← mock_lead_capture function
├── agent.py                   ← LangGraph state machine (main brain)
├── main.py                    ← entry point, chat loop
├── requirements.txt
├── .gitignore
└── README.md
