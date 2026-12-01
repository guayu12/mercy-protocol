import type { AvatarActionCue } from "../avatar/types";

type Event = { turn_id: string; sentence_id: string; action_id: string };

/** One instance per submitted request and renderer selection. Network and audio may arrive in either order. */
export class SentenceActions {
    private turn?: string;
    private playing?: string;
    private pending = new Map<string,string>();
    private consumed = new Set<string>();

    constructor(private allowed: ReadonlySet<string>, private emit: (cue: AvatarActionCue) => void) {}

    bind(turn: string) { this.turn ??= turn; }

    receive(event: Event) {
        if (!this.turn || event.turn_id !== this.turn || typeof event.sentence_id !== "string" || !event.sentence_id ||
            !this.allowed.has(event.action_id) || this.consumed.has(event.sentence_id) || this.pending.has(event.sentence_id)) return;
        this.pending.set(event.sentence_id,event.action_id);
        this.dispatch();
    }

    start(turn: string, sentence: string) {
        if (turn !== this.turn) return;
        this.playing = sentence;
        this.dispatch();
    }

    end(turn: string, sentence: string) {
        if (turn !== this.turn) return;
        if (this.playing === sentence) this.playing = undefined;
        this.pending.delete(sentence);
        this.consumed.add(sentence);
    }

    private dispatch() {
        const sentence = this.playing;
        if (!sentence) return;
        const id = this.pending.get(sentence);
        if (!id) return;
        this.pending.delete(sentence);
        this.consumed.add(sentence);
        this.emit({id, turnId:this.turn, sentenceId:sentence, eventId:`speech:${this.turn}:${sentence}`, timing:"sentenceStart", priority:"normal"});
    }
}
