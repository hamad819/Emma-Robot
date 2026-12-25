"""Emma AI entry point.

Runs the Emma AI main system implemented in emma_complete.py.
Secrets (Gemini/Twilio/WhatsApp) are read from environment
variables inside emma_complete.py — never hard-code them.
Module code is being split into vision/, voice/, conversation/,
robotics/, and interface/ folders over time.
"""

from emma_complete import main

if __name__ == "__main__":
    main()
