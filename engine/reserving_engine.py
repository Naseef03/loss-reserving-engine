import pandas as pd
import numpy as np


def cal_agetoage(data_triangle):
    # Produce age-to-age factor triangle
    agetoage = pd.DataFrame([(data_triangle.iloc[:, i+1] / data_triangle.iloc[:, i]) for i in range(data_triangle.shape[1]-1)]).T

    # Rename DataFrame columns with appropriate period 
    agetoage.columns = ([data_triangle.columns[i] + " - " + data_triangle.columns[i+1] for i in range(data_triangle.shape[1]-1)])

    return agetoage.round(3)


def cal_simpavg(agetoage, latest_n = [5, 3, 2]):
    """
    Calculates Simple Average factors
    agetoage: Age-to-Age Factors Triangular Data
    latest_n: list of latest n factors needed
    """
    # DataFrame to store Simple Average factors
    simpavg = pd.DataFrame(index=agetoage.columns)

    # Calculates Simple Averages using last 5, 3, and 2 years
    for i in latest_n:
        simpavg["Latest "+str(i)] = [col_data.dropna().tail(i).mean() for col_name, col_data in agetoage.items()]

    # Transpose to make periods the column
    return simpavg.T



def cal_medavg(agetoage, latest_n=[5]):
    """
    Calculates Medial Average factors
    agetoage: Age-to-Age Factors Triangular Data
    latest_n: list of latest n factors needed
    """
    # DataFrame to store medial averages
    medavg = pd.DataFrame(index=agetoage.columns)

    for i in latest_n:
        rows = []
        for col_name, col_data in agetoage.items():
            last_n = col_data.dropna().tail(i)

            # Check and decide to use simple avg (when n<=2) or medial average
            if len(last_n) <= 2:
                rows.append(last_n.mean())
            else:
                rows.append(last_n.sort_values()[1:-1].mean())

        medavg["Latest "+str(i)+"x1"] = rows

    return medavg.T


def cal_volavg(data_triangle, latest_n=[4, 3, 2]):
    """
    Calculates Volume-weighted Average factors
    data_triangle: Triangular Data of values
    latest_n: list of latest n factors needed
    """
    idx = [data_triangle.columns[i] + " - " + data_triangle.columns[i+1] for i in range(data_triangle.shape[1]-1)]
    volavg = pd.DataFrame(index=idx)

    for i in [4, 3, 2]:
        volavg["Latest "+str(i)] = [data_triangle.iloc[:, colnum+1].dropna().tail(i).sum()/data_triangle.iloc[:, colnum].dropna().tail(i+1)[:-1].sum() 
                                           for colnum in range(data_triangle.shape[1]-1)]

    return volavg.T


def cal_geoavg(agetoage, latest_n=[3]):
    """
    Calculates Medial Average factors
    agetoage: Age-to-Age Factors Triangular Data
    latest_n: list of latest n factors needed
    """
    geoavg = pd.DataFrame(index=agetoage.columns)
    for i in latest_n:
        geoavg["Latest "+str(i)] = [np.exp(np.log(col_data.dropna().tail(i)).mean()) for col_name, col_data in agetoage.items()]

    return geoavg.T


def cal_devfactors(data_triangle):
    """
    Calculates 
        Age-to-age factors, 
        simple average (last 5, 3, 2), 
        medial average(last 5),
        volume-weighted average (last 4, 3, 2),
        Geometric Average (last 3)
    Only the given latest will be found

    Input:
        data_triangle: Triangluar claims data
    Output:
        agetoage: Triangular Age-to-Age Factors
        avgfactors: Average Age-to-Age Factors
    """
    agetoage = cal_agetoage(data_triangle)

    avgfactors = pd.concat({
        "Simple Average": cal_simpavg(agetoage, latest_n=[5, 3, 2]),
        "Medial Average": cal_medavg(agetoage, latest_n=[5]),
        "Volume-weighted Average": cal_volavg(data_triangle, latest_n=[4, 3, 2]),
        "Geometric Average": cal_geoavg(agetoage, latest_n=[3])
    })

    return agetoage, avgfactors.round(3)


def cal_projtable(data_triangle, devfactor):
    """
    Calculates the projection table with columns
        Accident Year,
        Age of accident (months),
        Current Claim,
        CDF to Ultimate,
        Projected Ultimate Claim

    Input:
        - data_triangle: Triangular data of Claims
        - devfactor: The selected dev factor list containing dev factor for each dev interval in data_triangle including tail factor
    Output:
        - Projected table
    """
    
    cdf = devfactor[::-1].cumprod().iloc[::-1].round(3)
    cdf.index = data_triangle.columns[:]
        
        
    # Table to use as for ultimate claims projection
    projection_table = pd.DataFrame({
        "Accident Year": data_triangle.index,
        "Age of Accident Year (currently)": data_triangle.columns[::-1],
        "Claims (current)": [data_triangle.iloc[i, :].dropna().iloc[-1] for i in range(data_triangle.shape[1])],
        "CDF to Ultimate": cdf[::-1]
        }, index=None)

    # Calculate Ultimate Claim
    projection_table["Projected Ultimate Claims"] = (projection_table["Claims (current)"] * projection_table["CDF to Ultimate"]).round()
    return projection_table.reset_index(drop=True)


def cal_dev_table(repocl_projection_table, paicl_projection_table):
    dev_table = pd.DataFrame({
        ("Accident Year", ""): repocl_projection_table["Accident Year"],
        ("Claims (current)", "Reported"): repocl_projection_table["Claims (current)"],
        ("Claims (current)", "Paid"): paicl_projection_table["Claims (current)"],
        ("Projected Ultimate Claims", "Reported"): repocl_projection_table["Projected Ultimate Claims"],
        ("Projected Ultimate Claims", "Paid"): paicl_projection_table["Projected Ultimate Claims"]
    })

    dev_table[("Case Outstanding (Current)", "")] = dev_table[("Claims (current)", "Reported")] - dev_table[("Claims (current)", "Paid")]

    dev_table[("IBNR", "Reported")] = dev_table[("Projected Ultimate Claims", "Reported")] - dev_table[("Claims (current)", "Reported")]
    dev_table[("IBNR", "Paid")] = dev_table[("Projected Ultimate Claims", "Paid")] - dev_table[("Claims (current)", "Reported")]

    dev_table[("Unpaid claims Estimate", "Reported")] = dev_table[("IBNR", "Reported")] + dev_table[("Case Outstanding (Current)")]
    dev_table[("Unpaid claims Estimate", "Paid")] = dev_table[("IBNR", "Paid")] + dev_table[("Case Outstanding (Current)")]

    return dev_table
