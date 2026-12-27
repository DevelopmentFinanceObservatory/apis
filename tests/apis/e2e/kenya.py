"""Synthetic annual observations for the question-to-chart rehearsal."""

QUESTION = "population of Kenya"
# Match the recorded Search fixture's source, coverage and granularity.
YEARS = [str(year) for year in range(1960, 2025)]
VALUES = list(range(1, len(YEARS) + 1))
OBSERVATIONS = {
    "Count_Person|country/KEN": [
        {
            "provenanceId": "dc/base/WorldDevelopmentIndicators",
            "earliestDate": YEARS[0],
            "latestDate": YEARS[-1],
            "obsCount": len(YEARS),
            "dates": YEARS,
            "values": VALUES,
        }
    ]
}
