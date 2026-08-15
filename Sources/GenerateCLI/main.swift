import Foundation
import MiniMaxMusic3MLX

let lyrics = """
[intro]
Hej! Hej! Hej!

[verse]
Hej, śpiewam ci Tatry Tokyo już teraz
Na hali świt jak neon w Shibuya
Owce w chmurach, pociąg jedzie w górę
Serce bije w rytmie taiko i dzwonków
Ciupaga w dłoni, w drugiej bilet do Tokio

[pre-chorus]
Góralu, nie stój, skacz przez tory gwiazd
Sakura w śniegu, oscypek i jazz

[chorus]
Hej, hej, Tatry Tokyo
Śpiewam ci wiatr, śpiewam ci most
Hej, hej, Tatry Tokyo
Z hali do nieba, z nieba do nas
"""

let caption =
    "Genre: high-energy J-pop fused with Polish highland folk. BPM: 148. Key: G major. Language: Polish. Bright, youthful, powerful female lead vocal sings the Polish lyrics clearly from the first beat, festival cheer, folk shouts of hej. Driving J-pop drums, sparkling synth leads, punchy electric bass, Polish highland fiddle, accordion stabs, fujara and trombita hooks, clap-along folk choir, ciupaga-stomp. Major key, euphoric, danceable. Verse tight and rhythmic, pre-chorus lifts, chorus huge and anthemic with fiddle countermelody. High energy throughout, night-festival atmosphere, no ballad, no lo-fi, no instrumental-only intro."

let weights = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first
    ?? "/Users/mikomac/Developer/OSS/minimusic/weights/mlx-4bit")
let duration = Float(CommandLine.arguments.dropFirst(2).first ?? "45") ?? 45
let steps = Int(CommandLine.arguments.dropFirst(3).first ?? "30") ?? 30
let out = URL(fileURLWithPath: CommandLine.arguments.dropFirst(4).first
    ?? "/tmp/tatry-tokyo.wav")

print("load \(weights.path)")
let modules = try Music3Modules.loadConverted(root: weights)
print("generate duration=\(duration)s steps=\(steps)")
let url = try await generate(
    modules: modules,
    lyrics: lyrics,
    caption: caption,
    duration: duration,
    steps: steps,
    seed: 7,
    output: out
)
print("wrote \(url.path)")
