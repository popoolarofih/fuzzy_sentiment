"""
wsgi.py
Production WSGI entry point.
Usage:
    gunicorn -w 2 -b 0.0.0.0:5000 wsgi:application
"""
from app import app as application

if __name__ == "__main__":
    application.run()
