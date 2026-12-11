"""Team admin accounts shared through GitHub.

app/team_admins.json lists the project team's admin logins: email, name and a one-way scrypt password hash
(never the password itself). When the app starts, any listed admin that does not exist yet in this laptop's
database is created, so teammates who pull the repository can log in straight away. Everything else
(patients, other users, scans) stays local to each laptop.

Add or update an admin:   .venv\\Scripts\\python.exe -m flask --app run add-team-admin
Remove one from the file: .venv\\Scripts\\python.exe -m flask --app run remove-team-admin --email someone@example.com
"""
import json
from pathlib import Path

import click
from werkzeug.security import generate_password_hash

from .models import User, db


def team_file(app):
    path = app.config.get("TEAM_ADMINS_FILE")
    return Path(path) if path else None


def load_team(path):
    if not path or not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [a for a in data.get("admins", []) if a.get("email") and a.get("password_hash")]
    except (ValueError, OSError):
        return []


def save_team(path, admins):
    admins = sorted(admins, key=lambda a: a["email"])
    path.write_text(json.dumps({
        "about": "Team admin logins for NeuroScan AD. Passwords are stored only as one-way scrypt hashes. "
                 "Manage with: flask --app run add-team-admin / remove-team-admin",
        "admins": admins}, indent=2) + "\n", encoding="utf-8")


def seed_team_admins(app):
    """Create listed admins that are missing on this laptop. Existing accounts are never changed."""
    created = []
    for a in load_team(team_file(app)):
        email = a["email"].strip().lower()
        if not User.query.filter_by(email=email).first():
            db.session.add(User(email=email, name=a.get("name") or "Administrator", role="admin",
                                password_hash=a["password_hash"], is_active_account=True))
            created.append(email)
    if created:
        db.session.commit()
        app.logger.info("Team admins added on this laptop: %s", ", ".join(created))
    return created


def register_commands(app):
    @app.cli.command("add-team-admin")
    @click.option("--email", prompt=True)
    @click.option("--name", prompt=True)
    @click.password_option(help="Typed twice and hidden; only its hash is saved.")
    def add_team_admin(email, name, password):
        """Add or update a team admin in team_admins.json (shared through GitHub) and on this laptop."""
        email = email.strip().lower()
        if "@" not in email or "." not in email.split("@")[-1]:
            raise click.BadParameter("That does not look like an email address.", param_hint="--email")
        if len(password) < 8:
            raise click.BadParameter("Use at least 8 characters.", param_hint="--password")
        path = team_file(app)
        h = generate_password_hash(password)
        admins = [a for a in load_team(path) if a["email"].lower() != email]
        admins.append({"email": email, "name": name.strip(), "password_hash": h})
        save_team(path, admins)
        u = User.query.filter_by(email=email).first() or User(email=email)
        u.name, u.role, u.is_active_account, u.password_hash = name.strip(), "admin", True, h
        db.session.add(u)
        db.session.commit()
        click.echo(f"Team admin saved: {email}  ({len(admins)} in {path.name}). Push to GitHub to share it.")

    @app.cli.command("remove-team-admin")
    @click.option("--email", prompt=True)
    def remove_team_admin(email):
        """Remove an admin from team_admins.json (accounts already created on laptops are kept)."""
        email = email.strip().lower()
        path = team_file(app)
        admins = load_team(path)
        rest = [a for a in admins if a["email"].lower() != email]
        if len(rest) == len(admins):
            click.echo(f"{email} is not in {path.name}.")
            return
        save_team(path, rest)
        click.echo(f"Removed {email} from {path.name}. To block that login on a laptop, disable it on the User accounts page.")

    @app.cli.command("list-team-admins")
    def list_team_admins():
        """Show the team admins in team_admins.json."""
        admins = load_team(team_file(app))
        if not admins:
            click.echo("No team admins yet. Add one with: flask --app run add-team-admin")
        for a in admins:
            click.echo(f"{a['email']}  ({a.get('name', '')})")
