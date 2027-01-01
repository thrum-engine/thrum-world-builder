// As-recorded voices can have a smaller repertoire than alternate voices.
// The control that the viewer just chose takes priority.
export function reading(takes,line,voice,byVoice=false){
  return takes.find(t=>t.id===line&&t.voice===voice)
    ??takes.find(t=>byVoice?t.voice===voice:t.id===line)
}
