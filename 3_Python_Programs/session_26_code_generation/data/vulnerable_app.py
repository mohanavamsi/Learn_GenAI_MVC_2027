# Deliberately insecure example for the code-review demo. DO NOT use this code.
import sqlite3, pickle, os
from flask import Flask, request

app = Flask(__name__)
API_KEY = "sk-live-1234567890"                      # hard-coded secret


@app.route("/user")
def user():
    name = request.args.get("name")
    db = sqlite3.connect("app.db")
    return str(db.execute(f"SELECT * FROM users WHERE name = '{name}'").fetchall())   # SQL injection


@app.route("/load", methods=["POST"])
def load():
    return str(pickle.loads(request.data))           # unsafe deserialization


@app.route("/ping")
def ping():
    return os.popen("ping -c 1 " + request.args.get("host")).read()   # command injection
