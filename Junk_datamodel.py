# Trash DB file
"""
This is a file created just for experimenting with SQLModel, no actual DB implementation in the project
"""

# Printing Tables
from rich.console import Console
from rich.table import Table
# SQL Model
from sqlmodel import Field, SQLModel, create_engine, Session, select


class Hero(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    h_name: str
    age: int | None = None
# Class Hero is SQLModel model = SQL table
# Class Attributes = each table column
# Create each row of table = Model instance

# Create DB 1st
engine = create_engine("sqlite:///test.db")
SQLModel.metadata.create_all(engine)

hero_1 = Hero(name="Anb", h_name="Dive ")
hero_2 = Hero(name="sfs", h_name="Di")
hero_3 = Hero(name="sk", h_name="so", age=90)

# Add Data
with Session(engine) as session:
    session.add(hero_1)
    session.add(hero_2)
    session.add(hero_3)
    # OR 'session.add_all([hero_1, hero_2, hero_3])'
    session.commit()

# Query
with Session(engine) as session:
    statement = select(Hero).where(Hero.name == "sk")
    hero = session.exec(statement).all()
    # .all() returns a list for the table loop
    print(hero)

    table = Table(title="Query Hero")
    field_names = list(Hero.model_fields.keys())
# Automatically add column headers from model fields
    for field_name in field_names:
        table.add_column(field_name)
# Add rows (converting values to strings)
    for h in hero:
        row = [
            str(val) if (val := getattr(h, field)) is not None else "-"
            for field in field_names
        ]
    table.add_row(*row)
Console().print(table)




