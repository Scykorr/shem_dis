from app.report.verify import verify_report_against_claims


def test_changed_number_detected():
    claims = [
        {
            "claim_id": "C1",
            "text": "Доля составляет 12%",
            "status": "OBSERVED",
            "calc_ids": [],
        }
    ]
    report = {
        "report_draft": {
            "sections": [
                {
                    "section_type": "summary",
                    "heading": "Выводы",
                    "paragraphs": [{"text": "Доля составляет 18%", "claim_ids": ["C1"]}],
                }
            ]
        }
    }
    errors = verify_report_against_claims(claims=claims, report=report, figures=[], calculations={})
    assert any(e["code"] == "NUMBER_CHANGED" for e in errors)
