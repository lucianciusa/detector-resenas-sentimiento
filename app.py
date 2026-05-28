from transformers import pipeline
import gradio as gr

# 1. Cargamos el modelo en español de Hugging Face especializado en análisis de sentimiento
# Usamos 'pysentimiento', que entiende perfectamente el castellano y la ironía.
clasificador = pipeline("sentiment-analysis",
                        model="pysentimiento/robertuito-sentiment-analysis")

# 2. Creamos la función que procesará el texto
def analizar_opinion(texto):
    resultado = clasificador(texto)[0]
    label = resultado['label']
    score = resultado['score']

    # Formateamos el resultado para que quede súper visual en la pantalla
    if label == "POS":
        return f"😊 POSITIVO - Confianza: {score:.2%}"
    elif label == "NEG":
        return f"😡 NEGATIVO - Confianza: {score:.2%}"
    else:
        return f"😐 NEUTRO - Confianza: {score:.2%}"


# 3. Diseñamos la interfaz gráfica con Gradio
interfaz = gr.Interface(
    fn=analizar_opinion,
    inputs=gr.Textbox(
        lines=3,
        placeholder="Escribe o pega aquí la reseña del cliente...",
        label="Texto a analizar"
    ),
    outputs=gr.Textbox(lines=3, label="Análisis de Sentimiento"),
    title="Detector Inteligente de Reseñas",
    description="Introduce un comentario y la IA clasificará si el cliente está **contento**, **enfadado** o es **neutral**.",
    # Le aplicamos un tema moderno
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="indigo"),
    examples=[
        ["¡El producto es increíble! Superó totalmente mis expectativas. 😍"],
        ["Pésimo servicio al cliente. El envío tardó semanas. 😡"],
        ["El paquete llegó ayer por la tarde."],
    ]
)

# 4. Lanzamos la aplicación
if __name__ == "__main__":
    interfaz.launch()
