from app.schemas import AnswerResponse


def test_answer_response_with_sources():
    response = AnswerResponse(
        answer="The paper uses YOLO for object detection.",
        sources=[
            {
                "source": "yolo_paper.pdf",
                "page_number": 4,
            }
        ],
        not_found=False,
    )

    assert response.answer
    assert len(response.sources) == 1
    assert response.sources[0].source == "yolo_paper.pdf"
    assert response.sources[0].page_number == 4
    assert response.not_found is False


def test_answer_response_without_sources():
    response = AnswerResponse(
        answer="The available papers do not contain this information.",
        not_found=True,
    )

    assert response.sources == []
    assert response.not_found is True
