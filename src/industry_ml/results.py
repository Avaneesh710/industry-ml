
# Write analysis results into results schema

import pandas as pd
import psycopg
from psycopg import sql


#  delete, then insert, inside one transaction, so a results table is never half-written.
def replace_rows(conn: psycopg.Connection, table: str, frame : pd.DataFrame):
    # replace results table's content with frame, in one transaction

    schema, name = table.split(".")
    target = sql.Identifier(schema, name)
    columns = sql.SQL(", ").join(sql.Identifier(col) for col in frame.columns)
    placeholders = sql.SQL(", ").join([sql.Placeholder()] * len(frame.columns)) #  builds the right number of %s slots, one per column.
    insert = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
        target, columns, placeholders
    )
    rows = (
        frame.astype(object) # turns NumPy numbers into plain Python ones that psycopg understands, 
        .where(frame.notna(), None) # and where(…, None) turns NaN into NULL,
        .itertuples(index=False, name=None)
    )
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(sql.SQL("DELETE FROM {}").format(target))
        cur.executemany(insert, list(rows)) #  sends one prepared INSERT with many rows of values. For a few thousand rows it's simpler than COPY and plenty fast


def replace_models(conn: psycopg.Connection, table: str, frame : pd.DataFrame) -> None:
    # Replace only the rows of models present in frame, leaving other models' rows alone
    # Baselines and ML models share the same tables so each part quoted safely as identifier %I
    schema, name = table.split(".")
    target = sql.Identifier(schema, name)
    # Build "INSERT INTO t (col1, col2,...) VALUES (%s, %s,...) with one placeholder per column"
    columns = sql.SQL(", ").join(sql.Identifier(col) for col in frame.columns)
    placeholders = sql.SQL(", ").join(sql.Placeholder() * len(frame.columns))
    insert = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(target, columns, placeholders)

    # Plain py vals for psycopg, with NaN replaced by NULL and numoy numbers v=become floats
    rows = (
        frame.astype(object)
        .where(frame.notna(), None)
        .itertuples(index=False, name=None)
    )
    # Distinct model names in batch
    models = sorted(frame["model"].unique()) 

    # One transaction: either the old rows for these models are replaced by the
    # new ones, or (on any error) nothing changes at all.
    with conn.transaction(), conn.cursor() as cur:
        # "= ANY(%s)" compares against every element of a list: psycopg sends the
        # Python list as a Postgres array, so this deletes all listed models at once.
        cur.execute(
            sql.SQL("DELETE FROM {} WHERE model = ANY(%s)").format(target), (models,)
        )
        cur.executemany(insert, list(rows))

    

