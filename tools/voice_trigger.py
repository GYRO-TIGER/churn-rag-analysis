import os 
import subprocess
import speech_recognition as sr
import win32com.client

speaker = win32com.client.Dispatch("SAPI.SpVoice")
def say(text):
    speaker.speak(text)

def listen_and_execute():
    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    with mic as source:
        print("Listening...")
        say("Listening...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        command = recognizer.recognize_google(audio).lower()
        print(f"🗣️ You said: {command}")
        say(f"You said: {command}")

        if  "full" in command:
            print("✅ Running churn pipeline via PowerShell...")
            say("Running churn pipeline via PowerShell...")
            subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", "run2.ps1"], shell=True)
        elif "churn analysis" in command or "start churn" in command or "analysis" in command:
            print("✅ Running churn pipeline via PowerShell...")
            say("Running churn pipeline via PowerShell...")
            subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", "run.ps1"], shell=True)
        else:
            print("Command not recognized. Try saying: 'churn analysis' or 'Start churn' or 'analysis'.")
            say("Command not recognized. Try saying: 'churn analysis' or 'Start churn' or 'analysis'.")

    except sr.UnknownValueError:
        say("⚠️ Could not understand audio")
        print("⚠️ Could not understand audio")
    except sr.RequestError as e:
        print(f"⚠️ Speech Recognition service error: {e}")
        say(f"⚠️ Speech Recognition service error: {e}")


if __name__ == "__main__":
    while True:
        listen_and_execute()