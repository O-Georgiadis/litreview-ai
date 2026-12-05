import gradio as gr
from app.services.answering import generate_answer_with_context


def format_context(context):
    result = "<h2 style='color: #ff7800;'>Relevant Context</h2>\n\n"

    if not context:
        return result + "*No relevant context was retrieved.*"

    for chunk in context:
        source = chunk.get("source", "Unknown source")
        page = chunk.get("page_number")

        result += (
            f"<span style='color: #ff7800;'>"
            f"Source: {source} | Page: {page if page is not None else 'Unknown'}"
            f"</span>\n\n"
        )
        result += chunk["chunk_text"] + "\n\n"

    return result


def chat(history):

    if not history or history[-1]["role"] != "user":
        return history or [], "*Please enter a question.*"

    content = history[-1]["content"]

    # Extract text from Gradio's message format.
    if isinstance(content, list):
        last_message = "\n".join(
            block["text"]
            for block in content
            if (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
        )
    else:
        last_message = content if isinstance(content, str) else ""

    if not last_message.strip():
        return history, "*Please enter a question.*"

    response, context = generate_answer_with_context(last_message)

    answer = response.answer

    # Display citations returned by the Pydantic response.
    if response.sources:
        answer += "\n\n**Citations:**\n\n"

        for source in response.sources:
            page = (
                f"Page {source.page_number}"
                if source.page_number is not None
                else "Page unknown"
            )

            answer += f"- {source.source} — {page}\n"

    history.append({"role": "assistant", "content": answer})

    return history, format_context(context)


def main():
    def put_message_in_chatbot(message, history):

        history = history or []

        if not message or not message.strip():
            return "", history

        updated_history = history + [
            {"role": "user", "content": message}
        ]
        return "", updated_history
    
    theme = gr.themes.Soft(
        font=["Inter", "system-ui", "sans-serif"]
    )

    with gr.Blocks(title="LitReview AI") as ui:
        gr.Markdown(
            """
            # 📚 LitReview AI
            ### Academic Research Assistant
            Ask questions about your indexed research papers!
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                chatbot = gr.Chatbot(
                    label="💬 Conversation",
                    height=600,
                )

                message = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask a question about your research papers...",
                    show_label=False,
                )

            with gr.Column(scale=1):
                context_markdown = gr.Markdown(
                    label="📚 Retrieved Context",
                    value="*Retrieved context will appear here*",
                    container=True,
                    height=600,
                )

        message.submit(
            put_message_in_chatbot,
            inputs=[message, chatbot],
            outputs=[message, chatbot],
        ).then(
            chat,
            inputs=chatbot,
            outputs=[chatbot, context_markdown],
        )

    ui.launch(inbrowser=True, theme=theme)


if __name__ == "__main__":
    main()
