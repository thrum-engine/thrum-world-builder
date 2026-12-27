#!/usr/bin/env node
import {fileURLToPath,pathToFileURL} from 'node:url'
import {join} from 'node:path'
import {readFileSync} from 'node:fs'
const root=fileURLToPath(new URL('../',import.meta.url))
const {revision}=JSON.parse(readFileSync(join(root,'.grove','installed.json'),'utf8'))
if(!/^[a-f0-9]{20}$/.test(revision))throw Error('Invalid Grove revision')
const dir=join(root,'.grove','runtime',revision,'factory','scripts','grove')
const {main}=await import(pathToFileURL(join(dir,'cli.mjs')))
await main(root)
