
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