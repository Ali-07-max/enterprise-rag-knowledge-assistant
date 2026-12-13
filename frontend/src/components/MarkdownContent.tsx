
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'

const markdownComponents: Components = {
  h1: ({ children }) => (
    <h1 className="mb-3 mt-6 text-xl font-bold tracking-tight text-slate-950 first:mt-0">
      {children}
    </h1>
  ),

  h2: ({ children }) => (
    <h2 className="mb-2 mt-5 text-lg font-bold tracking-tight text-slate-900">
      {children}
    </h2>
  ),

  h3: ({ children }) => (
    <h3 className="mb-2 mt-4 text-base font-bold text-slate-900">
      {children}
    </h3>
  ),

  h4: ({ children }) => (
    <h4 className="mb-2 mt-3 text-sm font-bold text-slate-900">
      {children}
    </h4>
  ),

  p: ({ children }) => (
    <p className="my-3 break-words text-sm leading-7 text-slate-700">
      {children}
    </p>
  ),

  strong: ({ children }) => (
    <strong className="font-bold text-slate-900">{children}</strong>
  ),

  em: ({ children }) => (
    <em className="italic text-slate-700">{children}</em>
  ),

  ul: ({ children }) => (
    <ul className="my-3 list-disc space-y-1.5 pl-6 text-sm leading-7 marker:text-indigo-500">
      {children}
    </ul>
  ),

  ol: ({ children }) => (
    <ol className="my-3 list-decimal space-y-1.5 pl-6 text-sm leading-7 marker:font-semibold marker:text-indigo-600">
      {children}
    </ol>
  ),

  li: ({ children }) => (
    <li className="pl-1 text-slate-700">{children}</li>
  ),

  blockquote: ({ children }) => (
    <blockquote className="my-4 border-l-4 border-indigo-300 bg-indigo-50/60 py-2 pl-4 pr-3 text-sm text-slate-700">
      {children}
    </blockquote>
  ),

  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="font-medium text-indigo-600 underline decoration-indigo-300 underline-offset-2 hover:text-indigo-800"
    >
      {children}
    </a>
  ),

  code: ({ className, children }) => (
    <code
      className={
        className
          ? `${className} block bg-transparent px-0 py-0 font-mono text-xs leading-6 text-slate-100`
          : 'rounded-md bg-indigo-50 px-1.5 py-0.5 font-mono text-[0.85em] text-indigo-700'
      }
    >
      {children}
    </code>
  ),

  pre: ({ children }) => (
    <pre className="my-4 max-w-full overflow-x-auto rounded-xl bg-slate-950 p-4 text-slate-100">
      {children}
    </pre>
  ),

  table: ({ children }) => (
    <div className="my-4 max-w-full overflow-x-auto rounded-xl border border-slate-200">
      <table className="w-full border-collapse text-left text-xs">
        {children}
      </table>
    </div>
  ),

  thead: ({ children }) => (
    <thead className="bg-slate-100">{children}</thead>
  ),

  th: ({ children }) => (
    <th className="border-b border-slate-200 px-4 py-3 font-bold text-slate-800">
      {children}
    </th>
  ),

  td: ({ children }) => (
    <td className="border-b border-slate-100 px-4 py-3 leading-5 text-slate-700">
      {children}
    </td>
  ),

  hr: () => <hr className="my-5 border-slate-200" />,

  del: ({ children }) => (
    <del className="text-slate-500">{children}</del>
  ),

  input: ({ checked }) => (
    <input
      type="checkbox"
      checked={Boolean(checked)}
      disabled
      readOnly
      className="mr-2 align-middle accent-indigo-600"
    />
  ),
}

interface MarkdownContentProps {
  content: string
}

export default function MarkdownContent({
  content,
}: MarkdownContentProps) {
  return (
    <div className="max-w-none break-words text-sm leading-7 [&>*:first-child]:mt-0 [&>*:last-child]:mb-0">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={markdownComponents}
      >
        {content}
      </ReactMarkdown>
    </div>
  )
}
