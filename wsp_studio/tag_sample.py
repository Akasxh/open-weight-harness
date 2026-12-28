"""Fictional visitor requests for Starfall Ridge Observatory."""


def sample() -> dict:
    """Return a fresh catalog. The final service keeps its original tag."""
    return {
        "id": "demo",
        "domain": "Starfall Ridge Observatory",
        "topics": [
            {
                "name": "Telescope bookings",
                "scope": "Reserve, change or cancel a turn at the observatory telescope.",
                "examples": [
                    "Can I book a turn at the big telescope tonight?",
                    "Please move my telescope booking to Friday.",
                    "Is the dome telescope free for a private viewing?",
                    "I need to cancel my time at the eyepiece.",
                ],
                "checks": [
                    "Could I reserve the main telescope for my family?",
                    "Can we switch our telescope slot to a later night?",
                ],
            },
            {
                "name": "Meteor alerts",
                "scope": "Start or stop reminders about upcoming meteor showers.",
                "examples": [
                    "Please let me know when the next meteor shower peaks.",
                    "How do I sign up for shooting star alerts?",
                    "Can you stop sending me meteor shower reminders?",
                    "I want a text before the Perseids start.",
                ],
                "checks": [
                    "Could you email me when a meteor shower is due?",
                    "Please take me off the shooting star mailing list.",
                ],
            },
            {
                "name": "Camera rules",
                "scope": "Ask what visitors may photograph or film and what camera equipment they may use on site.",
                "examples": [
                    "Can I bring a tripod onto the viewing deck?",
                    "Is flash photography allowed inside the dome?",
                    "Do I need permission to film the night sky from the deck?",
                    "May I hold my phone camera up to the eyepiece?",
                ],
                "checks": [
                    "Are visitors allowed to take photos through the telescope?",
                    "Do I have to switch off my flash on the deck?",
                ],
            },
            {
                "name": "Sky map orders",
                "scope": "Ask about buying, collecting or receiving printed star charts and atlases from the shop.",
                "examples": [
                    "Where can I buy a paper chart of the constellations?",
                    "Do you ship the star atlas to my home?",
                    "How much does the foldout sky chart cost?",
                    "My order for a star map hasn't arrived.",
                ],
                "checks": [
                    "Can I pick up my constellation chart at the shop?",
                    "I'd like to order a printed map of the night sky.",
                ],
            },
        ],
    }
