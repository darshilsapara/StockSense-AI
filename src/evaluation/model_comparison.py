import pandas as pd


def comparison_table(results, metric, ascending):
    rows = []
    for name, values in results.items():
        row = {"Model": name}
        row.update(values)
        rows.append(row)

    return pd.DataFrame(rows).sort_values(metric, ascending=ascending).reset_index(drop=True)
