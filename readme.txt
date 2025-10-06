======= Revision Bot =======
AI support for Computer Science Students

Table of Contents

- Introductions
- Features
- Installation
- Usage
- Configuration
- Troubleshooting
- License
- Contact

===Introduction===
This is a project to demonstrate a system that can be implemented to support students with a Vector database populated by educational data.

===Features===
- A vector Database Management System. Both with a CLI and GUI implementation
- A chat Interface Both with a CLI and Web interface implementation

===Installation===
1. This project is designed to run on Linux
2. Make sure Python 3.12.3 and pip 24.0
3. Install required libraries
	```pip install requests```

===Usage===
To run the CLI Database manager:
	```python3 db_manager_cli.py```
To run the GUI Database manager:
	```python3 db_manager_gui.py```
To run the Chat CLI:
	```python3 chatbot_cli.py```
To run the Chat web interface:
	```streamlit run streamlit run chatbot_web.py```

===Configuration===
To make any modifications to the operations of the program access the "config.py". from here you can modify 
	1. Root Paths
	2. Logging directories
	3. Embedding model
	4. Chunking settings
	5. Search Settings
	6. Admin Password
	7. Rejection Threashold for the model
	8. Time to retrain the model
