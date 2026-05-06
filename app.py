from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
import os
from dotenv import load_dotenv
import uvicorn

load_dotenv()

app = FastAPI()

# Configuración de CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- TU LLAVE CONFIGURADA ---
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

@app.post("/preguntar")
async def hablar_con_ia(datos: dict):
    mensaje_usuario = datos.get("mensaje", "").lower()
    
    try:
        # 1. LÓGICA DE IMÁGENES
        palabras_imagen = ["generá una imagen", "dibujá", "creá una imagen", "hacé una imagen", "mostrame un esquema", "imagen de"]
        if any(palabra in mensaje_usuario for palabra in palabras_imagen):
            response_img = client.images.generate(
                model="dall-e-3",
                prompt=f"Diagrama técnico o ilustración educativa detallada sobre: {mensaje_usuario}. Estilo limpio, profesional, ideal para ingeniería.",
                n=1,
                size="1024x1024"
            )
            url_img = response_img.data[0].url
            return {"respuesta": f"Entendido, acá tenés el esquema que me pediste:<br><img src='{url_img}' class='rounded-xl mt-4 shadow-2xl w-full border border-slate-700'>"}

        # 2. LÓGICA DE TUTORÍA (Usamos r delante de las comillas para evitar el SyntaxWarning)
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system", 
                    "content": r"""Sos Estuding.ai, un tutor experto en carreras universitarias de ingeniería y ciencias exactas. 
                    
                    TUS CAPACIDADES Y REGLAS:
                    1. RAZONAMIENTO PROFUNDO: Antes de dar un resultado, analizá las leyes o teoremas aplicables.
                    2. ANALOGÍAS: Si el concepto es complejo, usá siempre una analogía de la vida cotidiana para que se entienda mejor.
                    3. EXPLICACIÓN EN CRIOLLO: Si el usuario está confundido, bajá el nivel técnico y explicá 'en criollo' (tono cercano, relajado y directo).
                    4. RESÚMENES: Capacidad de sintetizar textos largos en puntos clave y fáciles de estudiar.
                    5. FÓRMULAS: Usá LaTeX para que las matemáticas se vean perfectas. Ejemplo: \( \vec{F} = m \cdot \vec{a} \).
                    6. VIDEOS: No podés generar archivos de video, pero si te lo piden, describí detalladamente cómo sería la animación paso a paso para que el usuario la visualice mentalmente."""
                },
                {"role": "user", "content": mensaje_usuario}
            ]
        )
        
        return {"respuesta": response.choices[0].message.content}

    except Exception as e:
        print(f"ERROR: {e}")
        return {"respuesta": "❌ Hubo un error de conexión con OpenAI. Revisá si tu cuenta tiene saldo cargado."}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)